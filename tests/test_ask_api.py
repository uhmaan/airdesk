from pathlib import Path

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.answer import REFUSAL_TEXT
from app.config import Settings, get_settings
from app.db import get_session
from app.ingest import ingest_directory
from app.main import app
from app.models import Chunk
from app.routers.ask import get_llm


@pytest.fixture
def client(db_session, fake_llm, tmp_path: Path):
    (tmp_path / "baggage.md").write_text(
        "# Baggage\n\n## Extra bags\n\nQAR 220 online.\n", encoding="utf-8"
    )
    ingest_directory(db_session, fake_llm, tmp_path)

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


def test_ask_refuses_out_of_scope_question(client, fake_llm):
    response = client.post("/ask", json={"question": "What's the capital of France?"})

    assert response.status_code == 200
    assert response.json() == {"answer": REFUSAL_TEXT, "refused": True, "citations": []}
    assert fake_llm.chat_calls == []


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_ask_rejects_blank_or_too_long_questions(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_ask_returns_503_when_azure_is_unavailable(client, fake_llm, chunk):
    def down(*args, **kwargs):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://example.test"))

    fake_llm.chat_json = down

    response = client.post("/ask", json={"question": chunk.text})

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]


def test_ask_returns_502_when_the_model_reply_is_invalid(client, fake_llm, chunk):
    fake_llm.chat_replies = ["not json"]

    response = client.post("/ask", json={"question": chunk.text})

    assert response.status_code == 502
