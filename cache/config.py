"""Cache configuration, read from environment variables.

Every setting has a safe default so the app runs unchanged when no Redis
is configured: with CACHE_ENABLED=false (or Redis unreachable) every cache
layer becomes a pass-through.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


@dataclass(frozen=True)
class CacheSettings:
    enabled: bool
    redis_url: str
    key_prefix: str

    # Layer 1: semantic cache
    semantic_enabled: bool
    semantic_threshold: float  # cosine similarity needed for a hit (0-1)
    semantic_ttl_seconds: int

    # Layer 2: prompt cache (provider side, Azure OpenAI)
    # Optional routing hint sent as `prompt_cache_key`. Empty = not sent,
    # because not every Azure OpenAI API version accepts the parameter.
    prompt_cache_key: str

    # Layer 3: node / tool output cache
    tool_enabled: bool
    retrieval_ttl_seconds: int
    kpi_ttl_seconds: int

    # Layer 4: embedding cache
    embedding_enabled: bool
    embedding_ttl_seconds: int  # 0 = never expire (not advised with volatile-lru eviction)


def load_settings() -> CacheSettings:
    return CacheSettings(
        enabled=_bool("CACHE_ENABLED", True),
        # Must use database 0: the Redis query engine (vector index used by
        # the semantic cache) cannot create indexes in other databases.
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        key_prefix=os.getenv("CACHE_KEY_PREFIX", "invint"),
        semantic_enabled=_bool("SEMANTIC_CACHE_ENABLED", True),
        semantic_threshold=_float("SEMANTIC_CACHE_THRESHOLD", 0.95),
        semantic_ttl_seconds=_int("SEMANTIC_CACHE_TTL_SECONDS", 7 * 24 * 3600),
        prompt_cache_key=os.getenv("PROMPT_CACHE_KEY", ""),
        tool_enabled=_bool("TOOL_CACHE_ENABLED", True),
        retrieval_ttl_seconds=_int("RETRIEVAL_CACHE_TTL_SECONDS", 24 * 3600),
        kpi_ttl_seconds=_int("KPI_CACHE_TTL_SECONDS", 30 * 24 * 3600),
        embedding_enabled=_bool("EMBEDDING_CACHE_ENABLED", True),
        embedding_ttl_seconds=_int("EMBEDDING_CACHE_TTL_SECONDS", 30 * 24 * 3600),
    )


settings = load_settings()
