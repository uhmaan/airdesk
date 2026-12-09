"""One real call to each Azure OpenAI deployment, to prove the setup works.

Run:  python scripts/azure_smoke_test.py

Makes one embedding call and one chat call (costs a fraction of a cent).
Never prints the API key or endpoint.
"""

import sys
import time

from openai import AzureOpenAI

from app.config import get_settings

REQUIRED = [
    "azure_openai_endpoint",
    "azure_openai_api_key",
    "azure_openai_api_version",
    "azure_openai_chat_deployment",
    "azure_openai_embedding_deployment",
]


def main() -> int:
    settings = get_settings()

    missing = [
        name
        for name in REQUIRED
        if not getattr(settings, name) or "<" in str(getattr(settings, name))
    ]
    if missing or settings.azure_openai_api_key == "changeme":
        print("Fill these in .env first:", ", ".join(n.upper() for n in missing) or "API key")
        return 1

    client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )

    # 1. Embedding: text -> list of numbers
    start = time.perf_counter()
    emb = client.embeddings.create(
        model=settings.azure_openai_embedding_deployment,  # Azure: the deployment name
        input="How many checked bags can I bring?",
    )
    ms = (time.perf_counter() - start) * 1000
    vector = emb.data[0].embedding
    print(f"[embedding] deployment={settings.azure_openai_embedding_deployment}")
    print(f"  dimensions={len(vector)} (expected {settings.embedding_dimensions})")
    print(f"  first 3 values={[round(v, 4) for v in vector[:3]]}")
    print(f"  tokens={emb.usage.total_tokens}  latency={ms:.0f} ms")
    if len(vector) != settings.embedding_dimensions:
        print("  MISMATCH: the database column is vector(1536). Check the deployed model.")
        return 1

    # 2. Chat: a fixed instruction at temperature 0 (most deterministic output)
    start = time.perf_counter()
    chat = client.chat.completions.create(
        model=settings.azure_openai_chat_deployment,
        temperature=0,
        messages=[
            {"role": "system", "content": "Reply with exactly: pong"},
            {"role": "user", "content": "ping"},
        ],
    )
    ms = (time.perf_counter() - start) * 1000
    print(f"[chat] deployment={settings.azure_openai_chat_deployment}")
    print(f"  model={chat.model}")
    print(f"  reply={chat.choices[0].message.content!r}")
    print(
        f"  prompt_tokens={chat.usage.prompt_tokens} "
        f"completion_tokens={chat.usage.completion_tokens}  latency={ms:.0f} ms"
    )

    print("OK: both deployments work.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
