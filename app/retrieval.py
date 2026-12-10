"""Top-k vector search over policy chunks.

Run:  python -m app.retrieval "How many bags can I check on a Flex fare?"
"""

import sys
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.llm import LLMClient
from app.models import Chunk, Document


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int  # what the model cites
    source_path: str  # e.g. "pets.md"
    document_title: str
    text: str
    similarity: float  # cosine similarity: 1 = same direction, 0 = unrelated

    @property
    def heading(self) -> str:
        """The breadcrumb line every chunk starts with, e.g. "Pets > Pets in the cabin"."""
        return self.text.split("\n", 1)[0]


@dataclass(frozen=True)
class SearchResult:
    chunks: list[RetrievedChunk]  # best match first
    embedding_tokens: int  # tokens used to embed the question (for cost logging)

    @property
    def best_similarity(self) -> float | None:
        return self.chunks[0].similarity if self.chunks else None


def retrieve(session: Session, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
    """The top_k chunks closest to the query embedding, best first.

    SQL generated (roughly):
        SELECT chunks.*, documents.*, chunks.embedding <=> :query AS distance
        FROM chunks JOIN documents ON documents.id = chunks.document_id
        ORDER BY chunks.embedding <=> :query
        LIMIT :top_k

    ORDER BY <=> ... LIMIT is the shape the HNSW index (vector_cosine_ops) serves.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    distance = Chunk.embedding.cosine_distance(query_embedding)  # the <=> operator
    rows = session.execute(
        select(Chunk, Document, distance.label("distance"))
        .join(Document, Document.id == Chunk.document_id)
        .order_by(distance)
        .limit(top_k)
    ).all()

    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            source_path=document.source_path,
            document_title=document.title,
            text=chunk.text,
            similarity=1.0 - float(dist),
        )
        for chunk, document, dist in rows
    ]


def search(session: Session, llm: LLMClient, question: str, top_k: int) -> SearchResult:
    """Embed the question, then retrieve the closest chunks."""
    embedded = llm.embed([question])
    return SearchResult(
        chunks=retrieve(session, embedded.vectors[0], top_k),
        embedding_tokens=embedded.total_tokens,
    )


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python -m app.retrieval "your question" [top_k]')

    from app.config import get_settings
    from app.db import SessionLocal
    from app.llm import AzureOpenAIClient

    question = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else get_settings().retrieval_top_k

    with SessionLocal() as session:
        result = search(session, AzureOpenAIClient(), question, top_k)

    print(f"Q: {question}\n")
    for rank, chunk in enumerate(result.chunks, start=1):
        heading = chunk.text.split("\n", 1)[0]
        print(f"{rank}. {chunk.similarity:.3f}  [chunk {chunk.chunk_id}] {heading}")


if __name__ == "__main__":
    main()
