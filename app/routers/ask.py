from functools import lru_cache
from typing import Annotated

import openai
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.answer import AnswerFormatError, answer_question
from app.config import Settings, get_settings
from app.db import get_session
from app.llm import AzureOpenAIClient, LLMClient

router = APIRouter()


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


@router.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    session: Annotated[Session, Depends(get_session)],
    llm: Annotated[LLMClient, Depends(get_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponse:
    try:
        outcome = answer_question(
            session,
            llm,
            body.question,
            top_k=settings.retrieval_top_k,
            min_similarity=settings.refusal_min_similarity,
        )
    except openai.APIError as exc:
        # Rate limited (after retries), timeout, or Azure is down.
        raise HTTPException(
            status_code=503,
            detail="The answer service is temporarily unavailable. Please try again shortly.",
        ) from exc
    except AnswerFormatError as exc:
        raise HTTPException(
            status_code=502, detail="The answer service returned an invalid response."
        ) from exc

    return AskResponse(
        answer=outcome.answer,
        refused=outcome.refused,
        citations=[
            Citation(
                chunk_id=c.chunk_id,
                source_path=c.source_path,
                document_title=c.document_title,
                heading=c.text.split("\n", 1)[0],
                similarity=round(c.similarity, 3),
            )
            for c in outcome.citations
        ],
    )
