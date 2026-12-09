"""The boundary between the app and the language model provider.

The app only talks to the LLMClient interface. AzureOpenAIClient is the real
implementation; FakeLLMClient is a deterministic stand-in so tests never call
Azure (and never cost anything).
"""

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Protocol

from openai import AzureOpenAI

from app.config import Settings, get_settings

EMBEDDING_BATCH_SIZE = 64  # texts per embeddings request


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    total_tokens: int


class LLMClient(Protocol):
    """What the app needs from a model provider."""

    embedding_model: str

    def embed(self, texts: list[str]) -> EmbeddingResult:
        """One vector per input text, in the same order."""
        ...


class AzureOpenAIClient:
    """LLMClient backed by Azure OpenAI deployments."""

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        required = {
            "AZURE_OPENAI_ENDPOINT": settings.azure_openai_endpoint,
            "AZURE_OPENAI_API_KEY": settings.azure_openai_api_key,
            "AZURE_OPENAI_API_VERSION": settings.azure_openai_api_version,
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": settings.azure_openai_embedding_deployment,
        }
        missing = [name for name, value in required.items() if not value or "<" in value]
        if missing:
            raise RuntimeError(f"Missing Azure OpenAI settings in .env: {', '.join(missing)}")

        # max_retries: the SDK retries 429 (rate limited) and 5xx responses with
        # exponential backoff before raising.
        self._client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            max_retries=5,
        )
        self.embedding_model = settings.azure_openai_embedding_deployment
        self._dimensions = settings.embedding_dimensions

    def embed(self, texts: list[str]) -> EmbeddingResult:
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            response = self._client.embeddings.create(model=self.embedding_model, input=batch)
            # The API may return items out of order; sort by their index.
            for item in sorted(response.data, key=lambda d: d.index):
                if len(item.embedding) != self._dimensions:
                    raise RuntimeError(
                        f"Embedding has {len(item.embedding)} dimensions, "
                        f"expected {self._dimensions}"
                    )
                vectors.append(item.embedding)
            tokens += response.usage.total_tokens
        return EmbeddingResult(vectors=vectors, total_tokens=tokens)


@dataclass
class FakeLLMClient:
    """Deterministic LLMClient for tests: no network, same text -> same vector."""

    dimensions: int = 1536
    embedding_model: str = "fake-embedding"
    embed_calls: list[list[str]] = field(default_factory=list)

    def embed(self, texts: list[str]) -> EmbeddingResult:
        self.embed_calls.append(list(texts))
        return EmbeddingResult(
            vectors=[self.vector_for(text) for text in texts],
            total_tokens=sum(len(text.split()) for text in texts),
        )

    def vector_for(self, text: str) -> list[float]:
        """A unit-length pseudo-random vector seeded by the text."""
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = random.Random(seed)
        values = [rng.gauss(0.0, 1.0) for _ in range(self.dimensions)]
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]
