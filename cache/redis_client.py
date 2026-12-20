"""Shared Redis connection, data-version counter and hit/miss stats.

Caching must never take the app down: if Redis is disabled or unreachable,
`get_redis()` returns None and every cache layer falls through to the real
call. After a failed connection we wait RETRY_SECONDS before trying again,
so a missing Redis does not add a timeout to every request.
"""

import logging
import threading
import time

import redis

from cache.config import settings

logger = logging.getLogger(__name__)

RETRY_SECONDS = 30

_client: redis.Redis | None = None
_last_failure = 0.0
_lock = threading.Lock()


def key(*parts: object) -> str:
    """Build a namespaced Redis key, e.g. invint:emb:<model>:<hash>."""
    return ":".join([settings.key_prefix, *(str(p) for p in parts)])


def get_redis() -> redis.Redis | None:
    """Return a live Redis client, or None when caching is unavailable."""
    global _client, _last_failure

    if not settings.enabled:
        return None
    if _client is not None:
        return _client
    if time.monotonic() - _last_failure < RETRY_SECONDS:
        return None

    with _lock:
        if _client is not None:
            return _client
        try:
            client = redis.Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=2,
                socket_timeout=2,
                health_check_interval=30,
            )
            client.ping()
            _client = client
            logger.info("Connected to Redis cache at %s", _redacted_url())
        except redis.RedisError as exc:
            _last_failure = time.monotonic()
            logger.warning("Redis cache unavailable (%s); caching disabled for %ss", exc, RETRY_SECONDS)
            return None
    return _client


def mark_unavailable(exc: Exception) -> None:
    """Handle a Redis error raised while using the cache.

    Connection problems drop the client so we back off and retry later.
    Command errors (out of memory, a query the server rejects) only skip the
    cache for that call: the connection itself is fine.
    """
    global _client, _last_failure
    logger.warning("Redis cache error, bypassing cache: %s", exc)
    if isinstance(exc, (redis.ConnectionError, redis.TimeoutError)):
        _client = None
        _last_failure = time.monotonic()


def reset() -> None:
    """Forget the cached client (used by tests)."""
    global _client, _last_failure
    _client = None
    _last_failure = 0.0


def _redacted_url() -> str:
    url = settings.redis_url
    if "@" in url:
        scheme, rest = url.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return url


# ---------------------------------------------------------------------------
# Data version: bumped whenever documents are ingested. It is part of every
# semantic-cache and tool-cache key, so new reports make older cached answers
# and retrieval results miss instead of being served stale.
# ---------------------------------------------------------------------------

def data_version() -> int:
    client = get_redis()
    if client is None:
        return 0
    try:
        value = client.get(key("data_version"))
        return int(value) if value else 0
    except redis.RedisError as exc:
        mark_unavailable(exc)
        return 0


def bump_data_version() -> int:
    client = get_redis()
    if client is None:
        return 0
    try:
        return int(client.incr(key("data_version")))
    except redis.RedisError as exc:
        mark_unavailable(exc)
        return 0


# ---------------------------------------------------------------------------
# Hit / miss counters per layer, exposed at /api/cache/stats.
# ---------------------------------------------------------------------------

def record(layer: str, outcome: str, amount: int = 1) -> None:
    # Every cache, retrieval and guardrail outcome also goes on the current
    # request's trace (principle 4). Token counts have their own attributes.
    if layer != "prompt":
        from observability.tracing import record_event
        record_event(layer, outcome, amount)
    client = get_redis()
    if client is None or amount <= 0:
        return
    try:
        client.hincrby(key("stats", layer), outcome, amount)
    except redis.RedisError as exc:
        mark_unavailable(exc)


def stats() -> dict:
    client = get_redis()
    if client is None:
        return {"redis": "unavailable" if settings.enabled else "disabled"}
    result: dict = {"redis": "connected", "data_version": data_version(), "layers": {}}
    try:
        for layer in ("semantic", "prompt", "tool", "embedding", "guardrails", "feedback"):
            raw = client.hgetall(key("stats", layer))
            result["layers"][layer] = {k.decode(): int(v) for k, v in raw.items()}
    except redis.RedisError as exc:
        mark_unavailable(exc)
    return result
