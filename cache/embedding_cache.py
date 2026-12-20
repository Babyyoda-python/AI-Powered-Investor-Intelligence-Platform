"""Layer 4: embedding cache.

Wraps any LangChain `Embeddings` model. Each text is hashed (SHA-256) and its
vector stored in Redis as packed float32 bytes, so re-ingesting a report,
re-running the semantic chunker, or embedding a repeated chat question never
calls the embedding API twice for the same text.

Equivalent to LangChain's CacheBackedEmbeddings + RedisStore, written here
directly so it needs no extra packages and degrades to a pass-through when
Redis is down.
"""

import hashlib
from array import array

import redis
from langchain_core.embeddings import Embeddings

from cache import redis_client
from cache.config import settings


def _pack(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def _unpack(raw: bytes) -> list[float]:
    values = array("f")
    values.frombytes(raw)
    return values.tolist()


class CachedEmbeddings(Embeddings):
    """Embeddings model with a Redis read-through cache."""

    def __init__(self, underlying: Embeddings, namespace: str) -> None:
        self.underlying = underlying
        # Namespace by model/deployment: vectors from different models must never mix.
        self.namespace = namespace

    def _key(self, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return redis_client.key("emb", self.namespace, digest)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = redis_client.get_redis() if settings.embedding_enabled else None
        if client is None or not texts:
            return self.underlying.embed_documents(texts)

        keys = [self._key(text) for text in texts]
        try:
            cached = client.mget(keys)
        except redis.RedisError as exc:
            redis_client.mark_unavailable(exc)
            return self.underlying.embed_documents(texts)

        vectors: list[list[float] | None] = [_unpack(raw) if raw else None for raw in cached]
        missing = [i for i, vector in enumerate(vectors) if vector is None]

        if missing:
            # Embed each distinct missing text once, even if it repeats in the batch.
            unique_texts = list(dict.fromkeys(texts[i] for i in missing))
            fresh = dict(zip(unique_texts, self.underlying.embed_documents(unique_texts)))
            for i in missing:
                vectors[i] = fresh[texts[i]]
            try:
                pipe = client.pipeline(transaction=False)
                ttl = settings.embedding_ttl_seconds or None
                for text, vector in fresh.items():
                    pipe.set(self._key(text), _pack(vector), ex=ttl)
                pipe.execute()
            except redis.RedisError as exc:
                redis_client.mark_unavailable(exc)

        redis_client.record("embedding", "hits", len(texts) - len(missing))
        redis_client.record("embedding", "misses", len(missing))
        return vectors  # type: ignore[return-value]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
