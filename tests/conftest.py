"""Tests run against a real Redis 8 (query engine needed for the semantic
cache), e.g. `docker compose up -d redis`. They are skipped if none is
reachable at REDIS_URL. Azure services are replaced by fakes."""

import hashlib
import math
import os
import random
import uuid

import pytest

# Isolate test keys from anything else in the same Redis (the key prefix
# does it: indexes can only be created in database 0).
os.environ["CACHE_KEY_PREFIX"] = f"invint-test-{uuid.uuid4().hex[:8]}"
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")

from langchain_core.embeddings import Embeddings  # noqa: E402

from cache import redis_client  # noqa: E402


class FakeEmbeddings(Embeddings):
    """Deterministic unit vectors; `aliases` maps a text to another text's
    vector plus a small perturbation, to simulate paraphrases."""

    dims = 64

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.aliases: dict[str, tuple[str, float]] = {}

    def _vector(self, text: str) -> list[float]:
        if text in self.aliases:
            base, noise = self.aliases[text]
            rng = random.Random(text)
            vec = [v + rng.uniform(-noise, noise) for v in self._vector(base)]
        else:
            rng = random.Random(hashlib.sha256(text.encode()).digest())
            vec = [rng.gauss(0, 1) for _ in range(self.dims)]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        self.calls.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def redis_conn():
    redis_client.reset()
    client = redis_client.get_redis()
    if client is None:
        pytest.skip("Redis not reachable at REDIS_URL")
    yield client
    for k in client.scan_iter(f"{redis_client.settings.key_prefix}:*"):
        client.delete(k)
    for name in client.execute_command("FT._LIST"):
        name = name.decode() if isinstance(name, bytes) else name
        if name.startswith(redis_client.settings.key_prefix):
            client.ft(name).dropindex(delete_documents=True)
    redis_client.reset()


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()
