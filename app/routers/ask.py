import logging
import time
from functools import lru_cache
from typing import Annotated

import openai
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.answer import AnswerError, AnswerFormatError, AskOutcome, answer_question
from app.config import Settings, get_settings
from app.db import get_session
from app.llm import AzureOpenAIClient, LLMClient
from app.logging_store import log_request

logger = logging.getLogger(__name__)
router = APIRouter()

UNAVAILABLE = "The answer service is temporarily unavailable. Please try again shortly."
INVALID_REPLY = "The answer service returned an invalid response."
INTERNAL_ERROR = "Something went wrong while answering. Please try again."


@lru_cache
def get_llm() -> LLMClient:
    """The real client, created once. Tests replace this with a fake."""
    return AzureOpenAIClient()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Citation(BaseModel):
    chunk_id: int
    source_path: str
    document_title: str
    heading: str
    similarity: float


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[Citation]
    request_id: int | None  # the log entry: GET /logs/{request_id}


@router.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    session: Annotated[Session, Depends(get_session)],
    llm: Annotated[LLMClient, Depends(get_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponse:
    started = time.perf_counter()
    try:
        outcome = answer_question(
            session,
            llm,
            body.question,
            top_k=settings.retrieval_top_k,
            min_similarity=settings.refusal_min_similarity,
        )
    except AnswerFormatError as exc:
        failure = (502, INVALID_REPLY, exc, exc.outcome)
    except AnswerError as exc:  # the chat call failed
        failure = (503, UNAVAILABLE, exc, exc.outcome)
    except openai.APIError as exc:  # the embedding call failed, before any outcome existed
        failure = (503, UNAVAILABLE, exc, None)
    except Exception as exc:  # a bug, or the database is down
        logger.exception("Unexpected error in /ask")
        failure = (500, INTERNAL_ERROR, exc, None)
    else:
        request_id = _log(session, settings, llm, body.question, started, 200, outcome)
        return _response(outcome, request_id)

    status_code, message, exc, partial = failure
    session.rollback()  # a failed query leaves the transaction unusable until rolled back
    error = f"{type(exc).__name__}: {exc}"
    request_id = _log(session, settings, llm, body.question, started, status_code, partial, error)
    raise HTTPException(
        status_code=status_code, detail={"message": message, "request_id": request_id}
    ) from exc


def _log(
    session: Session,
    settings: Settings,
    llm: LLMClient,
    question: str,
    started: float,
    status_code: int,
    outcome: AskOutcome | None,
    error: str | None = None,
) -> int | None:
    """Write the log row. A logging failure must never cost the user their answer."""
    try:
        row = log_request(
            session,
            settings,
            question=question,
            status_code=status_code,
            total_ms=round((time.perf_counter() - started) * 1000, 1),
            embedding_model=llm.embedding_model,
            outcome=outcome,
            error=error,
        )
        return row.id
    except Exception:
        logger.exception("Could not write the request log")
        session.rollback()
        return None


def _response(outcome: AskOutcome, request_id: int | None) -> AskResponse:
    return AskResponse(
        answer=outcome.answer,
        refused=outcome.refused,
        citations=[
            Citation(
                chunk_id=c.chunk_id,
                source_path=c.source_path,
                document_title=c.document_title,
                heading=c.heading,
                similarity=round(c.similarity, 3),
            )
            for c in outcome.citations
        ],
        request_id=request_id,
    )
