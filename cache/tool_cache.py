"""Layer 3: node / tool output cache.

`@tool_cache("name", ttl)` caches a deterministic function's JSON-serialisable
result in Redis. The key is a SHA-256 hash of the function's arguments plus
the current data version, so ingesting a new report invalidates every cached
result without having to find and delete keys.

Used for Azure AI Search retrieval and KPI extraction, the slow external
lookups in this app.
"""

import functools
import hashlib
import inspect
import json
import logging
from collections.abc import Callable
from typing import Any

import redis

from cache import redis_client
from cache.config import settings

logger = logging.getLogger(__name__)


def _args_hash(func: Callable, args: tuple, kwargs: dict, ignore: set[str]) -> str:
    bound = inspect.signature(func).bind(*args, **kwargs)
    bound.apply_defaults()
    params = {k: v for k, v in bound.arguments.items() if k not in ignore}
    payload = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tool_cache(name: str, ttl_seconds: int | Callable[[], int], ignore: tuple[str, ...] = ("self",)):
    """Cache a function's return value in Redis.

    Args:
        name: Cache namespace, e.g. "retrieval".
        ttl_seconds: Expiry in seconds, or a callable returning it.
        ignore: Argument names left out of the key (clients, `self`).
    """
    ignored = set(ignore)

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            client = redis_client.get_redis() if settings.tool_enabled else None
            if client is None:
                return func(*args, **kwargs)

            cache_key = redis_client.key(
                "tool", name, f"v{redis_client.data_version()}", _args_hash(func, args, kwargs, ignored)
            )
            try:
                raw = client.get(cache_key)
            except redis.RedisError as exc:
                redis_client.mark_unavailable(exc)
                return func(*args, **kwargs)

            if raw is not None:
                redis_client.record("tool", f"{name}_hits")
                return json.loads(raw)

            redis_client.record("tool", f"{name}_misses")
            result = func(*args, **kwargs)
            ttl = ttl_seconds() if callable(ttl_seconds) else ttl_seconds
            try:
                client.set(cache_key, json.dumps(result, default=str), ex=ttl or None)
            except (redis.RedisError, TypeError, ValueError) as exc:
                logger.warning("Could not cache %s result: %s", name, exc)
            return result

        return wrapper

    return decorator
