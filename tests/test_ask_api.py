from decimal import Decimal
from pathlib import Path

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.answer import REFUSAL_TEXT
from app.config import Settings, get_settings
from app.db import get_session
from app.ingest import ingest_directory
from app.main import app
from app.models import Chunk, RequestLog
from app.routers.ask import get_llm


@pytest.fixture
def client(db_session, fake_llm, tmp_path: Path):
    (tmp_path / "baggage.md").write_text(
        "# Baggage\n\n## Extra bags\n\nQAR 220 online.\n", encoding="utf-8"
    )
    ingest_directory(db_session, fake_llm, tmp_path)
    fake_llm.embed_calls.clear()

    # Swap the real database session, Azure client and settings for test versions.
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[get_llm] = lambda: fake_llm
    app.dependency_overrides[get_settings] = lambda: Settings(
        retrieval_top_k=3, refusal_min_similarity=0.30
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def chunk(db_session) -> Chunk:
    return db_session.scalar(select(Chunk).where(Chunk.text.contains("QAR 220")))


def _log(db_session, request_id: int) -> RequestLog:
    row = db_session.get(RequestLog, request_id)
    assert row is not None
    return row


def _azure_down(*args, **kwargs):
    raise openai.APIConnectionError(request=httpx.Request("POST", "https://example.test"))


# ------------------------------------------------------------ answers


def test_ask_returns_answer_with_citations(client, fake_llm, chunk):
    fake_llm.chat_replies = [
        {"answer": "QAR 220 if added online.", "citations": [chunk.id], "refused": False}
    ]

    response = client.post("/ask", json={"question": chunk.text})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "QAR 220 if added online."
    assert body["refused"] is False
    assert body["citations"] == [
        {
            "chunk_id": chunk.id,
            "source_path": "baggage.md",
            "document_title": "Baggage",
            "heading": "Baggage > Extra bags",
            "similarity": 1.0,
        }
    ]
    assert isinstance(body["request_id"], int)


def test_answer_is_logged_with_tokens_cost_and_timings(client, fake_llm, chunk, db_session):
    fake_llm.chat_replies = [
        {"answer": "QAR 220 if added online.", "citations": [chunk.id, 9999], "refused": False}
    ]

    body = client.post("/ask", json={"question": chunk.text}).json()
    row = _log(db_session, body["request_id"])

    assert row.question == chunk.text
    assert row.status_code == 200
    assert row.answer == "QAR 220 if added online."
    assert row.refused is False and row.refusal_reason is None and row.error is None
    assert row.retrieved[0] == {
        "chunk_id": chunk.id,
        "source_path": "baggage.md",
        "heading": "Baggage > Extra bags",
        "similarity": 1.0,
    }
    assert row.best_similarity == pytest.approx(1.0)
    assert row.cited_chunk_ids == [chunk.id]
    assert row.dropped_citation_ids == [9999]
    assert row.chat_model == "fake-chat" and row.embedding_model == "fake-embedding"
    assert row.embedding_tokens > 0 and row.prompt_tokens > 0 and row.completion_tokens > 0
    assert row.cost_usd > Decimal(0)
    assert row.retrieval_ms is not None and row.generation_ms is not None
    assert row.total_ms >= row.retrieval_ms + row.generation_ms
    assert row.created_at is not None


# ------------------------------------------------------------ refusals


def test_ask_refuses_out_of_scope_question_and_logs_it(client, fake_llm, db_session):
    response = client.post("/ask", json={"question": "What's the capital of France?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == REFUSAL_TEXT
    assert body["refused"] is True
    assert body["citations"] == []
    assert fake_llm.chat_calls == []

    row = _log(db_session, body["request_id"])
    assert row.refused is True
    assert row.refusal_reason == "low_similarity"
    assert len(row.retrieved) == 1  # still recorded, to see how close it came
    assert row.chat_model is None and row.prompt_tokens == 0
    assert row.generation_ms is None


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_invalid_questions_get_422_and_are_not_logged(client, db_session, question):
    assert client.post("/ask", json={"question": question}).status_code == 422
    assert db_session.scalar(select(func.count()).select_from(RequestLog)) == 0


# ------------------------------------------------------------ failures


def test_chat_outage_returns_503_and_logs_the_partial_request(client, fake_llm, chunk, db_session):
    fake_llm.chat_json = _azure_down

    response = client.post("/ask", json={"question": chunk.text})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "temporarily unavailable" in detail["message"]

    row = _log(db_session, detail["request_id"])
    assert row.status_code == 503
    assert row.answer is None and row.refused is False
    assert row.error.startswith("ChatUnavailableError: Chat model call failed")
    assert row.retrieved  # retrieval had worked, so we know what would have been sent
    assert row.embedding_tokens > 0


def test_embedding_outage_returns_503_and_is_logged(client, fake_llm, db_session):
    fake_llm.embed = _azure_down

    response = client.post("/ask", json={"question": "How many bags?"})

    assert response.status_code == 503
    row = _log(db_session, response.json()["detail"]["request_id"])
    assert row.error.startswith("APIConnectionError")
    assert row.retrieved == [] and row.best_similarity is None
    assert row.cost_usd == Decimal(0)


def test_invalid_model_reply_returns_502_and_is_logged(client, fake_llm, chunk, db_session):
    fake_llm.chat_replies = ["not json"]

    response = client.post("/ask", json={"question": chunk.text})

    assert response.status_code == 502
    row = _log(db_session, response.json()["detail"]["request_id"])
    assert row.error.startswith("AnswerFormatError")
    assert row.prompt_tokens > 0 and row.cost_usd > Decimal(0)  # we paid for that reply


def test_unexpected_error_returns_500_and_is_logged(client, fake_llm, chunk, db_session):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    fake_llm.chat_json = broken

    response = client.post("/ask", json={"question": chunk.text})

    assert response.status_code == 500
    row = _log(db_session, response.json()["detail"]["request_id"])
    assert row.error == "RuntimeError: boom"


def test_answer_still_returned_when_the_log_write_fails(client, fake_llm, monkeypatch):
    def db_down(*args, **kwargs):
        raise RuntimeError("log table unavailable")

    monkeypatch.setattr("app.routers.ask.log_request", db_down)

    response = client.post("/ask", json={"question": "What's the capital of France?"})

    assert response.status_code == 200
    assert response.json()["request_id"] is None
