from pathlib import Path

import pytest
from sqlalchemy import select

from app.ingest import ingest_directory
from app.models import Chunk
from app.retrieval import retrieve, search

POLICIES = {
    "baggage.md": "# Baggage\n\n## Cabin bag\n\n7 kg.\n\n## Checked bag\n\n23 kg.\n",
    "pets.md": "# Pets\n\n## Cabin\n\nUp to 8 kg.\n\n## Hold\n\nUp to 32 kg.\n",
    "seats.md": "# Seats\n\n## Exit rows\n\nAge 15 or over.\n",
}


@pytest.fixture
def ingested(db_session, fake_llm, tmp_path: Path):
    for name, text in POLICIES.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    ingest_directory(db_session, fake_llm, tmp_path)
    return db_session


def _chunk(session, text_fragment: str) -> Chunk:
    return session.scalar(select(Chunk).where(Chunk.text.contains(text_fragment)))


def test_exact_text_match_ranks_first_with_similarity_near_one(ingested, fake_llm):
    target = _chunk(ingested, "Up to 32 kg.")

    results = retrieve(ingested, fake_llm.vector_for(target.text), top_k=3)

    assert results[0].chunk_id == target.id
    assert results[0].source_path == "pets.md"
    assert results[0].document_title == "Pets"
    assert results[0].similarity == pytest.approx(1.0, abs=1e-6)


def test_returns_top_k_results_best_first(ingested, fake_llm):
    results = retrieve(ingested, fake_llm.vector_for("anything"), top_k=3)

    assert len(results) == 3
    scores = [r.similarity for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


def test_top_k_larger_than_chunk_count_returns_all_chunks(ingested, fake_llm):
    results = retrieve(ingested, fake_llm.vector_for("anything"), top_k=50)
    assert len(results) == 5  # 2 baggage + 2 pets + 1 seats


def test_empty_database_returns_no_results(db_session, fake_llm):
    assert retrieve(db_session, fake_llm.vector_for("anything"), top_k=5) == []


def test_top_k_must_be_positive(db_session, fake_llm):
    with pytest.raises(ValueError):
        retrieve(db_session, fake_llm.vector_for("anything"), top_k=0)


def test_search_embeds_the_question_once_and_reports_tokens(ingested, fake_llm):
    target = _chunk(ingested, "Age 15 or over.")
    calls_before = len(fake_llm.embed_calls)

    result = search(ingested, fake_llm, target.text, top_k=2)

    assert fake_llm.embed_calls[calls_before:] == [[target.text]]
    assert result.chunks[0].chunk_id == target.id
    assert result.best_similarity == pytest.approx(1.0, abs=1e-6)
    assert result.embedding_tokens > 0
