"""Ingestion: load policy files -> clean -> chunk -> embed -> store.

Safe to re-run. For each file:
  - same path, same content hash -> skipped (no embedding calls, no cost)
  - same path, new content hash  -> old document and its chunks replaced
  - new path                     -> inserted
Documents whose file no longer exists are removed.

Run:  python -m app.ingest            (uses data/policies)
      python -m app.ingest --path other/folder
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chunking import chunk_markdown, clean_text, content_hash, extract_title
from app.llm import LLMClient
from app.models import Chunk, Document

DEFAULT_POLICY_DIR = Path("data/policies")


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_written: int = 0
    embedding_tokens: int = 0

    def summary(self) -> str:
        return (
            f"added {len(self.added)}, updated {len(self.updated)}, "
            f"unchanged {len(self.unchanged)}, removed {len(self.removed)}; "
            f"{self.chunks_written} chunks written, {self.embedding_tokens} embedding tokens"
        )


def ingest_directory(session: Session, llm: LLMClient, directory: Path) -> IngestReport:
    """Bring the database in line with the Markdown files in `directory`."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Policy folder not found: {directory}")

    report = IngestReport()
    files = sorted(directory.glob("*.md"))
    # Paths are stored relative to the folder, with forward slashes, so the
    # same file has the same source_path on Windows and Linux.
    seen = {path.relative_to(directory).as_posix() for path in files}

    for path in files:
        _ingest_file(session, llm, path, path.relative_to(directory).as_posix(), report)

    stale = session.scalars(select(Document).where(Document.source_path.not_in(seen))).all()
    for document in stale:
        session.delete(document)  # its chunks go too (ON DELETE CASCADE)
        report.removed.append(document.source_path)
    session.commit()

    return report


def _ingest_file(
    session: Session, llm: LLMClient, path: Path, source_path: str, report: IngestReport
) -> None:
    text = clean_text(path.read_text(encoding="utf-8"))
    digest = content_hash(text)

    existing = session.scalar(select(Document).where(Document.source_path == source_path))
    if existing is not None and existing.content_hash == digest:
        report.unchanged.append(source_path)
        return

    pieces = chunk_markdown(text)
    # Embed before touching the database: if Azure fails, nothing is half-written.
    embeddings = llm.embed([piece.text for piece in pieces]) if pieces else None

    if existing is not None:
        session.delete(existing)
        session.flush()  # run the DELETE now so the source_path is free again

    document = Document(
        title=extract_title(text, fallback=path.stem),
        source_path=source_path,
        content_hash=digest,
        chunks=[
            Chunk(
                chunk_index=piece.index,
                text=piece.text,
                token_count=piece.token_count,
                embedding=vector,
            )
            for piece, vector in zip(pieces, embeddings.vectors if embeddings else [], strict=True)
        ],
    )
    session.add(document)
    session.commit()  # one transaction per file

    (report.updated if existing is not None else report.added).append(source_path)
    report.chunks_written += len(pieces)
    report.embedding_tokens += embeddings.total_tokens if embeddings else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest policy documents into the database.")
    parser.add_argument("--path", type=Path, default=DEFAULT_POLICY_DIR)
    args = parser.parse_args()

    from app.db import SessionLocal
    from app.llm import AzureOpenAIClient

    with SessionLocal() as session:
        report = ingest_directory(session, AzureOpenAIClient(), args.path)

    for label, names in [
        ("added", report.added),
        ("updated", report.updated),
        ("removed", report.removed),
    ]:
        for name in names:
            print(f"  {label:8} {name}")
    print(report.summary())


if __name__ == "__main__":
    main()
