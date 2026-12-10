"""Read the request log: GET /logs (list) and GET /logs/{id} (one request in full)."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.db import get_session
from app.logging_store import get_request, list_requests

router = APIRouter(prefix="/logs", tags=["logs"])


class LogSummary(BaseModel):
    """One row of the list: enough to spot the request worth opening."""

    # Build straight from a RequestLog object (reads attributes, not dict keys).
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    question: str
    status_code: int
    refused: bool
    refusal_reason: str | None
    best_similarity: float | None
    cost_usd: float
    total_ms: float | None
    error: str | None


class RetrievedEntry(BaseModel):
    chunk_id: int
    source_path: str
    heading: str
    similarity: float


class LogDetail(LogSummary):
    """Everything stored about one request."""

    answer: str | None
    retrieved: list[RetrievedEntry]
    cited_chunk_ids: list[int]
    dropped_citation_ids: list[int]
    chat_model: str | None
    embedding_model: str | None
    embedding_tokens: int
    prompt_tokens: int
    completion_tokens: int
    retrieval_ms: float | None
    generation_ms: float | None


class LogPage(BaseModel):
    items: list[LogSummary]
    total: int  # rows matching the filters, for paging
    limit: int
    offset: int


@router.get("", response_model=LogPage)
def read_logs(
    session: Annotated[Session, Depends(get_session)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    refused: Annotated[
        bool | None, Query(description="Only refusals (true) or answers (false)")
    ] = None,
    failed: Annotated[bool | None, Query(description="Only failed requests (non-200)")] = None,
) -> LogPage:
    rows, total = list_requests(session, limit=limit, offset=offset, refused=refused, failed=failed)
    return LogPage(
        items=[LogSummary.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{request_id}", response_model=LogDetail)
def read_log(request_id: int, session: Annotated[Session, Depends(get_session)]) -> LogDetail:
    row = get_request(session, request_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Request {request_id} not found")
    return LogDetail.model_validate(row)
