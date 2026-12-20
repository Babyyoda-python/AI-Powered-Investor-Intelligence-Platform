"""Remember each chat answer for a while, so it can be rated.

Only rated answers are kept for good (in PostgreSQL); everything else expires
from Redis after FEEDBACK_WINDOW_HOURS (default 24). Questions are already
PII-redacted when they get here.
"""

import json
import logging
import os
import re
import uuid

import redis

from cache import redis_client

logger = logging.getLogger("invint.feedback")

_ANSWER_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_CONTEXT_CHARS = 20_000


def window_seconds() -> int:
    try:
        return int(float(os.getenv("FEEDBACK_WINDOW_HOURS", "24")) * 3600)
    except ValueError:
        return 24 * 3600


def _key(answer_id: str) -> str:
    return redis_client.key("answer", answer_id)


def is_answer_id(value: str) -> bool:
    return bool(_ANSWER_ID.match(value or ""))


def remember_answer(record: dict) -> str | None:
    """Store an answer's details; returns its answer_id, or None without Redis."""
    client = redis_client.get_redis()
    if client is None:
        return None
    contexts, total = [], 0
    for chunk in record.get("contexts") or []:
        if total + len(chunk) > MAX_CONTEXT_CHARS:
            break
        contexts.append(chunk)
        total += len(chunk)
    answer_id = uuid.uuid4().hex
    try:
        client.set(_key(answer_id), json.dumps({**record, "contexts": contexts}, default=str), ex=window_seconds())
    except redis.RedisError as exc:
        redis_client.mark_unavailable(exc)
        return None
    return answer_id


def load_answer(answer_id: str) -> dict | None:
    if not is_answer_id(answer_id):
        return None
    client = redis_client.get_redis()
    if client is None:
        return None
    try:
        raw = client.get(_key(answer_id))
    except redis.RedisError as exc:
        redis_client.mark_unavailable(exc)
        return None
    return json.loads(raw) if raw else None
