"""Layer 1: semantic cache (front door of /api/chat).

Stores every answered question with its embedding in a Redis vector index
(Redis 8 query engine). A new question is embedded and compared with past
questions in the same scope; if the closest one has cosine similarity at or
above SEMANTIC_CACHE_THRESHOLD (default 0.95), its answer is returned and the
whole pipeline (retrieval + LLM) is skipped.

Scope = company + year + data version, so:
  * an answer about Apple 2024 is never served for a Tesla question, and
  * ingesting a new report starts a fresh scope (old answers stop matching).
"""

import hashlib
import logging
import re
import time
from array import array
from dataclasses import dataclass

import redis
from langchain_core.embeddings import Embeddings
from redis.commands.search.field import NumericField, TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from cache import redis_client
from cache.config import settings

logger = logging.getLogger(__name__)


@dataclass
class SemanticHit:
    answer: str
    matched_question: str
    similarity: float
    key: str = ""  # Redis key of the cached entry, for eviction


def _normalise(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip()


def _scope(company: str | None, year: int | None) -> str:
    raw = f"{(company or '*').strip().lower()}|{year or '*'}|v{redis_client.data_version()}"
    # Hex digest: safe inside a TAG query without escaping.
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class SemanticCache:
    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self._ready_dims: set[int] = set()

    # Index name and key prefix include the vector size, so switching to an
    # embedding model with another dimension creates a new index cleanly.
    @staticmethod
    def _index_name(dims: int) -> str:
        return redis_client.key("idx", "sem", dims)

    @staticmethod
    def _prefix(dims: int) -> str:
        return redis_client.key("sem", dims) + ":"

    def _ensure_index(self, client: redis.Redis, dims: int) -> None:
        if dims in self._ready_dims:
            return
        index = client.ft(self._index_name(dims))
        try:
            index.info()
        except redis.ResponseError:
            index.create_index(
                fields=[
                    TagField("scope"),
                    NumericField("created_at"),
                    VectorField(
                        "embedding",
                        "HNSW",
                        {"TYPE": "FLOAT32", "DIM": dims, "DISTANCE_METRIC": "COSINE"},
                    ),
                ],
                definition=IndexDefinition(prefix=[self._prefix(dims)], index_type=IndexType.HASH),
            )
            logger.info("Created semantic cache index %s", self._index_name(dims))
        self._ready_dims.add(dims)

    def lookup(self, question: str, company: str | None = None, year: int | None = None) -> SemanticHit | None:
        client = redis_client.get_redis() if settings.semantic_enabled else None
        if client is None:
            return None
        try:
            vector = self.embeddings.embed_query(_normalise(question))
            dims = len(vector)
            self._ensure_index(client, dims)
            query = (
                Query(f"(@scope:{{{_scope(company, year)}}})=>[KNN 1 @embedding $vec AS distance]")
                .sort_by("distance")
                .return_fields("question", "answer", "distance")
                .dialect(2)
            )
            result = client.ft(self._index_name(dims)).search(
                query, query_params={"vec": array("f", vector).tobytes()}
            )
        except redis.RedisError as exc:
            redis_client.mark_unavailable(exc)
            return None

        if result.docs:
            doc = result.docs[0]
            similarity = 1.0 - float(doc.distance)
            if similarity >= settings.semantic_threshold:
                redis_client.record("semantic", "hits")
                return SemanticHit(answer=doc.answer, matched_question=doc.question,
                                   similarity=similarity, key=doc.id)

        redis_client.record("semantic", "misses")
        return None

    def store(self, question: str, answer: str, company: str | None = None, year: int | None = None) -> str | None:
        """Cache an answer. Returns the entry's key (for eviction), or None."""
        client = redis_client.get_redis() if settings.semantic_enabled else None
        if client is None or not answer:
            return None
        try:
            question = _normalise(question)
            vector = self.embeddings.embed_query(question)  # served from the embedding cache
            dims = len(vector)
            self._ensure_index(client, dims)
            scope = _scope(company, year)
            entry_key = self._prefix(dims) + hashlib.sha256(f"{scope}|{question}".encode()).hexdigest()
            client.hset(
                entry_key,
                mapping={
                    "scope": scope,
                    "question": question,
                    "answer": answer,
                    "created_at": int(time.time()),
                    "embedding": array("f", vector).tobytes(),
                },
            )
            if settings.semantic_ttl_seconds:
                client.expire(entry_key, settings.semantic_ttl_seconds)
            return entry_key
        except redis.RedisError as exc:
            redis_client.mark_unavailable(exc)
            return None

    @staticmethod
    def evict(entry_key: str) -> bool:
        """Remove one cached answer (used when a user marks it wrong).

        Only keys under this cache's own prefix are deleted.
        """
        client = redis_client.get_redis()
        if client is None or not entry_key or not entry_key.startswith(redis_client.key("sem") + ":"):
            return False
        try:
            removed = bool(client.delete(entry_key))
        except redis.RedisError as exc:
            redis_client.mark_unavailable(exc)
            return False
        if removed:
            redis_client.record("semantic", "evicted")
        return removed
