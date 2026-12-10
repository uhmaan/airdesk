from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.db import get_session
from app.main import app
from app.models import RequestLog


@pytest.fixture
def client(db_session):
    app.dependency_overrides[get_session] = lambda: db_session
    yield TestClient(app)
    app.dependency_overrides.clear()


def _add(db_session, question: str, *, status_code=200, refused=False, **fields) -> RequestLog:
    row = RequestLog(question=question, status_code=status_code, refused=refused, **fields)
    db_session.add(row)
    db_session.commit()
    return row


@pytest.fixture
def logs(db_session) -> list[RequestLog]:
    """Four requests, oldest first: an answer, a refusal, a failure, another answer."""
    return [
        _add(db_session, "q1 answered", answer="A1", cost_usd=Decimal("0.000387")),
        _add(db_session, "q2 refused", refused=True, refusal_reason="low_similarity"),
        _add(db_session, "q3 failed", status_code=503, error="APIConnectionError: down"),
        _add(db_session, "q4 answered", answer="A4"),
    ]


# ------------------------------------------------------------ GET /logs


def test_list_is_newest_first_with_total(client, logs):
    body = client.get("/logs").json()

    assert [item["question"] for item in body["items"]] == [
        "q4 answered",
        "q3 failed",
        "q2 refused",
        "q1 answered",
    ]
    assert body["total"] == 4
    assert body["limit"] == 50 and body["offset"] == 0


def test_list_item_shape(client, logs):
    item = client.get("/logs").json()["items"][-1]  # q1

    assert set(item) == {
        "id", "created_at", "question", "status_code", "refused", "refusal_reason",
        "best_similarity", "cost_usd", "total_ms", "error",
    }  # fmt: skip
    assert item["cost_usd"] == 0.000387  # a JSON number, not a string


def test_paging(client, logs):
    body = client.get("/logs", params={"limit": 2, "offset": 1}).json()

    assert [item["question"] for item in body["items"]] == ["q3 failed", "q2 refused"]
    assert body["total"] == 4  # total ignores paging


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"refused": "true"}, ["q2 refused"]),
        ({"refused": "false"}, ["q4 answered", "q3 failed", "q1 answered"]),
        ({"failed": "true"}, ["q3 failed"]),
        ({"failed": "false"}, ["q4 answered", "q2 refused", "q1 answered"]),
        ({"refused": "false", "failed": "false"}, ["q4 answered", "q1 answered"]),
    ],
)
def test_filters(client, logs, params, expected):
    body = client.get("/logs", params=params).json()

    assert [item["question"] for item in body["items"]] == expected
    assert body["total"] == len(expected)


def test_empty_log(client):
    assert client.get("/logs").json() == {"items": [], "total": 0, "limit": 50, "offset": 0}


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 201}, {"offset": -1}])
def test_invalid_paging_is_rejected(client, params):
    assert client.get("/logs", params=params).status_code == 422


# ------------------------------------------------------------ GET /logs/{id}


def test_detail_returns_everything(client, db_session):
    row = _add(
        db_session,
        "How much is an extra bag?",
        answer="QAR 220 online.",
        retrieved=[
            {
                "chunk_id": 11,
                "source_path": "baggage-checked.md",
                "heading": "Bags",
                "similarity": 0.55,
            }
        ],
        best_similarity=0.55,
        cited_chunk_ids=[11],
        dropped_citation_ids=[9999],
        chat_model="gpt-4.1-mini",
        embedding_model="text-embedding-3-small",
        embedding_tokens=9,
        prompt_tokens=836,
        completion_tokens=33,
        cost_usd=Decimal("0.000387"),
        retrieval_ms=270.0,
        generation_ms=820.5,
        total_ms=1091.2,
    )

    body = client.get(f"/logs/{row.id}").json()

    assert body["id"] == row.id
    assert body["answer"] == "QAR 220 online."
    assert body["retrieved"][0]["source_path"] == "baggage-checked.md"
    assert body["cited_chunk_ids"] == [11]
    assert body["dropped_citation_ids"] == [9999]
    assert (body["embedding_tokens"], body["prompt_tokens"], body["completion_tokens"]) == (
        9,
        836,
        33,
    )
    assert body["generation_ms"] == 820.5


def test_detail_of_a_failed_request(client, logs):
    body = client.get(f"/logs/{logs[2].id}").json()

    assert body["status_code"] == 503
    assert body["answer"] is None
    assert body["error"] == "APIConnectionError: down"
    assert body["retrieved"] == []


def test_unknown_id_is_404(client):
    response = client.get("/logs/123456")
    assert response.status_code == 404
    assert response.json() == {"detail": "Request 123456 not found"}
