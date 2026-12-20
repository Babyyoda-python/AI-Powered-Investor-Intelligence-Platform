"""POST /api/feedback (rate an answer) and GET /api/feedback/summary."""

import logging

from fastapi import APIRouter
from pydantic import BaseModel, field_validator

from cache import redis_client
from cache.semantic_cache import SemanticCache
from database.postgres_sql import get_engine
from feedback.answers import is_answer_id, load_answer
from feedback.store import RATINGS, REASONS, feedback_summary, save_feedback
from guardrails.inputs import InputRejected, clean_text
from guardrails.pii import redact_pii
from observability.tracing import set_attributes

router = APIRouter()
logger = logging.getLogger("invint.feedback")

MAX_COMMENT_CHARS = 1000


class FeedbackRequest(BaseModel):
    answer_id: str
    rating: str
    reason: str | None = None
    comment: str | None = None

    @field_validator("answer_id")
    @classmethod
    def _answer_id(cls, value: str) -> str:
        if not is_answer_id(value):
            raise InputRejected("Unknown answer.")
        return value

    @field_validator("rating")
    @classmethod
    def _rating(cls, value: str) -> str:
        if value not in RATINGS:
            raise InputRejected("Rating must be 'up' or 'down'.")
        return value

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str | None) -> str | None:
        if value in (None, ""):
            return None
        if value not in REASONS:
            raise InputRejected("Unknown reason.")
        return value

    @field_validator("comment")
    @classmethod
    def _comment(cls, value: str | None) -> str | None:
        value = clean_text(value or "")
        if len(value) > MAX_COMMENT_CHARS:
            raise InputRejected(f"Comments are limited to {MAX_COMMENT_CHARS} characters.")
        return value or None


@router.post("/feedback", status_code=201)
def submit_feedback(request: FeedbackRequest):
    answer = load_answer(request.answer_id)
    if answer is None:
        raise InputRejected("This answer can no longer be rated.", status_code=410)

    # Comments are free text: same PII guardrail as questions.
    comment = redact_pii(request.comment).text if request.comment else None
    reason = request.reason if request.rating == "down" else None

    feedback_id = save_feedback(get_engine(), request.answer_id, request.rating, reason, comment, answer)

    # A wrong answer must not be served again from the semantic cache.
    evicted = False
    if request.rating == "down" and answer.get("cache_key"):
        evicted = SemanticCache.evict(answer["cache_key"])

    redis_client.record("feedback", request.rating)
    set_attributes(**{
        "invint.feedback.rating": request.rating,
        "invint.feedback.reason": reason,
        # The rated answer's trace: join on it in Application Insights.
        "invint.feedback.answer_trace_id": answer.get("trace_id"),
        "invint.feedback.cache_evicted": evicted,
    })
    logger.info("Feedback %s on answer %s (%s)", request.rating, request.answer_id, reason or "-")
    return {"feedback_id": feedback_id, "cache_evicted": evicted}


@router.get("/feedback/summary")
def summary(days: int = 30):
    if not 1 <= days <= 365:
        raise InputRejected("days must be between 1 and 365.")
    return feedback_summary(get_engine(), days)


@router.get("/feedback/reasons")
def reasons():
    return REASONS
