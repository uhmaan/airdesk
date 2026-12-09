from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.ingest import ingest_directory
from app.models import Chunk, Document

BAGS = "# Checked baggage\n\nIntro.\n\n## Extra bags\n\nQAR 220 online.\n"
SEATS = "# Seat selection\n\n## Exit rows\n\nYou must be at least 15.\n"


@pytest.fixture
def policy_dir(tmp_path: Path) -> Path:
    (tmp_path / "baggage.md").write_text(BAGS, encoding="utf-8")
    (tmp_path / "seats.md").write_text(SEATS, encoding="utf-8")
    return tmp_path


def _counts(session) -> tuple[int, int]:
    return (
        session.scalar(select(func.count()).select_from(Document)),
        session.scalar(select(func.count()).select_from(Chunk)),
    )


def test_first_run_stores_documents_and_chunks(db_session, fake_llm, policy_dir):
    report = ingest_directory(db_session, fake_llm, policy_dir)

    assert sorted(report.added) == ["baggage.md", "seats.md"]
    assert _counts(db_session) == (2, 3)  # baggage: intro + extra bags; seats: exit rows

    doc = db_session.scalar(select(Document).where(Document.source_path == "baggage.md"))
    assert doc.title == "Checked baggage"
    assert [c.chunk_index for c in sorted(doc.chunks, key=lambda c: c.chunk_index)] == [0, 1]
    assert len(doc.chunks[0].embedding) == fake_llm.dimensions


def test_second_run_skips_unchanged_files_and_makes_no_embedding_calls(
    db_session, fake_llm, policy_dir
):
    ingest_directory(db_session, fake_llm, policy_dir)
    calls_after_first_run = len(fake_llm.embed_calls)

    report = ingest_directory(db_session, fake_llm, policy_dir)

    assert sorted(report.unchanged) == ["baggage.md", "seats.md"]
    assert report.added == report.updated == []
    assert len(fake_llm.embed_calls) == calls_after_first_run  # nothing re-embedded
    assert _counts(db_session) == (2, 3)  # no duplicates


def test_line_ending_change_alone_counts_as_unchanged(db_session, fake_llm, policy_dir):
    ingest_directory(db_session, fake_llm, policy_dir)
    (policy_dir / "baggage.md").write_bytes(BAGS.replace("\n", "\r\n").encode("utf-8"))

    report = ingest_directory(db_session, fake_llm, policy_dir)

    assert "baggage.md" in report.unchanged


def test_edited_file_replaces_its_chunks(db_session, fake_llm, policy_dir):
    ingest_directory(db_session, fake_llm, policy_dir)
    (policy_dir / "baggage.md").write_text(BAGS.replace("QAR 220", "QAR 255"), encoding="utf-8")

    report = ingest_directory(db_session, fake_llm, policy_dir)

    assert report.updated == ["baggage.md"]
    assert report.unchanged == ["seats.md"]
    texts = db_session.scalars(select(Chunk.text)).all()
    assert any("QAR 255" in t for t in texts)
    assert not any("QAR 220" in t for t in texts)
    assert _counts(db_session) == (2, 3)


def test_deleted_file_is_removed_with_its_chunks(db_session, fake_llm, policy_dir):
    ingest_directory(db_session, fake_llm, policy_dir)
    (policy_dir / "seats.md").unlink()

    report = ingest_directory(db_session, fake_llm, policy_dir)

    assert report.removed == ["seats.md"]
    assert _counts(db_session) == (1, 2)


def test_embedding_failure_writes_nothing_for_that_file(db_session, fake_llm, policy_dir):
    def broken_embed(texts):
        raise RuntimeError("Azure is down")

    fake_llm.embed = broken_embed

    with pytest.raises(RuntimeError, match="Azure is down"):
        ingest_directory(db_session, fake_llm, policy_dir)

    db_session.rollback()
    assert _counts(db_session) == (0, 0)


def test_missing_folder_raises_a_clear_error(db_session, fake_llm, tmp_path):
    with pytest.raises(FileNotFoundError, match="Policy folder not found"):
        ingest_directory(db_session, fake_llm, tmp_path / "nope")
