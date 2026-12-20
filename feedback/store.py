"""PostgreSQL storage for ratings (SQLAlchemy Core: also runs on SQLite in tests)."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
    select,
)

metadata = MetaData()

chat_feedback = Table(
    "chat_feedback",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("answer_id", String(32), nullable=False, unique=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("rating", String(4), nullable=False),          # "up" | "down"
    Column("reason", String(20)),                          # see REASONS
    Column("comment", Text),                               # PII-redacted
    Column("question", Text, nullable=False),              # PII-redacted
    Column("answer", Text, nullable=False),
    Column("company", String(100)),
    Column("year", Integer),
    Column("contexts", JSON),                              # retrieved chunks
    Column("semantic_hit", Boolean),
    Column("trace_id", String(32)),
    Column("prompt_version", String(16)),
    Column("data_version", String(16)),
    Column("app_version", String(64)),
    # Triage, filled in by a reviewer (see docs): wrong_answer,
    # wrong_retrieval, missing_data, ux, not_a_problem.
    Column("triage", String(20)),
)

RATINGS = ("up", "down")
REASONS = {
    "incorrect": "The answer or a figure is wrong",
    "incomplete": "Information is missing",
    "irrelevant": "It doesn't answer my question",
    "other": "Something else",
}


def create_feedback_table(engine) -> None:
    metadata.create_all(engine, tables=[chat_feedback])


def save_feedback(engine, answer_id: str, rating: str, reason: str | None,
                  comment: str | None, answer: dict) -> int:
    """Insert, or update if this answer was already rated (latest rating wins)."""
    now = datetime.now(timezone.utc)
    values = {
        "rating": rating,
        "reason": reason,
        "comment": comment,
        "updated_at": now,
    }
    with engine.begin() as connection:
        existing = connection.execute(
            select(chat_feedback.c.id).where(chat_feedback.c.answer_id == answer_id)
        ).scalar()
        if existing is not None:
            connection.execute(chat_feedback.update().where(chat_feedback.c.id == existing).values(**values))
            return existing
        result = connection.execute(chat_feedback.insert().values(
            answer_id=answer_id,
            created_at=now,
            question=answer.get("question", ""),
            answer=answer.get("answer", ""),
            company=answer.get("company"),
            year=answer.get("year"),
            contexts=answer.get("contexts") or [],
            semantic_hit=bool(answer.get("semantic_hit")),
            trace_id=answer.get("trace_id"),
            prompt_version=answer.get("prompt_version"),
            data_version=str(answer.get("data_version")) if answer.get("data_version") is not None else None,
            app_version=answer.get("app_version"),
            **values,
        ))
        return result.inserted_primary_key[0]


def feedback_summary(engine, days: int = 30) -> dict:
    """Counts for the last `days` days, overall and per prompt version."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    c = chat_feedback.c
    with engine.connect() as connection:
        by_rating = dict(connection.execute(
            select(c.rating, func.count()).where(c.updated_at >= since).group_by(c.rating)
        ).all())
        by_reason = dict(connection.execute(
            select(c.reason, func.count()).where(c.updated_at >= since, c.rating == "down").group_by(c.reason)
        ).all())
        by_prompt = connection.execute(
            select(c.prompt_version, c.rating, func.count()).where(c.updated_at >= since)
            .group_by(c.prompt_version, c.rating)
        ).all()
    up, down = by_rating.get("up", 0), by_rating.get("down", 0)
    prompts: dict = {}
    for version, rating, count in by_prompt:
        prompts.setdefault(version or "unknown", {"up": 0, "down": 0})[rating] = count
    return {
        "days": days,
        "up": up,
        "down": down,
        "satisfaction": round(up / (up + down), 3) if up + down else None,
        "down_reasons": {k or "none": v for k, v in by_reason.items()},
        "by_prompt_version": prompts,
    }


def thumbs_down(engine, days: int = 30) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    with engine.connect() as connection:
        rows = connection.execute(
            select(chat_feedback).where(chat_feedback.c.rating == "down", chat_feedback.c.updated_at >= since)
            .order_by(chat_feedback.c.updated_at)
        ).mappings().all()
    return [dict(r) for r in rows]
