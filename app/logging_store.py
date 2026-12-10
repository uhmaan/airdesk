"""The request log: one row in `requests` per /ask call, including failures.

Writes happen here; reads for GET /logs live here too, so all knowledge of the
table's shape stays in one file.
"""

from decimal import ROUND_HALF_UP, Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.answer import AskOutcome
from app.config import Settings
from app.models import RequestLog

MAX_ERROR_LENGTH = 2000
_PER_MILLION = Decimal(1_000_000)
_MICRO_DOLLAR = Decimal("0.000001")  # the column stores 6 decimal places


def estimate_cost_usd(
    settings: Settings, embedding_tokens: int, prompt_tokens: int, completion_tokens: int
) -> Decimal:
    """Estimated price of one request, from token counts and list prices.

    Decimal, not float, so totals over thousands of requests add up exactly.
    Prices go through str() so 0.40 becomes Decimal("0.4"), not 0.40000000000000002.
    """
    cost = (
        embedding_tokens * Decimal(str(settings.embedding_usd_per_1m))
        + prompt_tokens * Decimal(str(settings.chat_input_usd_per_1m))
        + completion_tokens * Decimal(str(settings.chat_output_usd_per_1m))
    ) / _PER_MILLION
    return cost.quantize(_MICRO_DOLLAR, rounding=ROUND_HALF_UP)


def log_request(
    session: Session,
    settings: Settings,
    *,
    question: str,
    status_code: int,
    total_ms: float,
    embedding_model: str | None,
    outcome: AskOutcome | None = None,
    error: str | None = None,
) -> RequestLog:
    """Store one request and commit. `outcome` is None if it failed before retrieval finished."""
    row = RequestLog(
        question=question,
        status_code=status_code,
        error=error[:MAX_ERROR_LENGTH] if error else None,
        embedding_model=embedding_model,
        total_ms=total_ms,
    )

    if outcome is not None:
        # Only a 200 has an answer to show. A failed request keeps its partial
        # details (chunks, tokens, timings) but no answer and no refusal.
        if status_code == 200:
            row.answer = outcome.answer
            row.refused = outcome.refused
            row.refusal_reason = outcome.refusal_reason
            row.cited_chunk_ids = [c.chunk_id for c in outcome.citations]
        row.retrieved = [
            {
                "chunk_id": c.chunk_id,
                "source_path": c.source_path,
                "heading": c.heading,
                "similarity": round(c.similarity, 4),
            }
            for c in outcome.retrieved
        ]
        row.best_similarity = outcome.best_similarity
        row.dropped_citation_ids = outcome.dropped_citation_ids
        row.chat_model = outcome.chat_model
        row.embedding_tokens = outcome.embedding_tokens
        row.prompt_tokens = outcome.prompt_tokens
        row.completion_tokens = outcome.completion_tokens
        row.retrieval_ms = outcome.retrieval_ms
        row.generation_ms = outcome.generation_ms if outcome.chat_model or error else None

    row.cost_usd = estimate_cost_usd(
        settings, row.embedding_tokens or 0, row.prompt_tokens or 0, row.completion_tokens or 0
    )

    session.add(row)
    session.commit()
    return row


def list_requests(
    session: Session,
    *,
    limit: int,
    offset: int = 0,
    refused: bool | None = None,
    failed: bool | None = None,
) -> tuple[list[RequestLog], int]:
    """A page of log rows, newest first, plus how many rows match the filters in total."""
    query = select(RequestLog)
    if refused is not None:
        query = query.where(RequestLog.refused.is_(refused))
    if failed is True:
        query = query.where(RequestLog.status_code != 200)
    elif failed is False:
        query = query.where(RequestLog.status_code == 200)

    total = session.scalar(select(func.count()).select_from(query.subquery()))
    rows = session.scalars(query.order_by(RequestLog.id.desc()).limit(limit).offset(offset)).all()
    return list(rows), total or 0


def get_request(session: Session, request_id: int) -> RequestLog | None:
    return session.get(RequestLog, request_id)
