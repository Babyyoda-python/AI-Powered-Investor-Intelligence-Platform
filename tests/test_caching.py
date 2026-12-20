import dataclasses

import pytest

from cache import redis_client
from cache.embedding_cache import CachedEmbeddings
from cache.semantic_cache import SemanticCache
from cache.tool_cache import tool_cache


# ---------------------------------------------------------------- layer 4

def test_embedding_cache_calls_api_once_per_text(redis_conn, fake_embeddings):
    cached = CachedEmbeddings(fake_embeddings, namespace="test-model")

    first = cached.embed_documents(["alpha", "beta", "alpha"])
    assert fake_embeddings.calls == ["alpha", "beta"]  # duplicate in batch embedded once

    second = cached.embed_documents(["beta", "gamma"])
    assert fake_embeddings.calls == ["alpha", "beta", "gamma"]  # only the new text
    assert second[0] == pytest.approx(first[1], abs=1e-6)
    assert cached.embed_query("alpha") == pytest.approx(first[0], abs=1e-6)
    assert len(fake_embeddings.calls) == 3


def test_embedding_cache_is_namespaced_by_model(redis_conn, fake_embeddings):
    CachedEmbeddings(fake_embeddings, namespace="model-a").embed_query("alpha")
    CachedEmbeddings(fake_embeddings, namespace="model-b").embed_query("alpha")
    assert fake_embeddings.calls == ["alpha", "alpha"]


# ---------------------------------------------------------------- layer 3

def test_tool_cache_hits_and_invalidates_on_new_data(redis_conn):
    calls = []

    @tool_cache("unit", ttl_seconds=60, ignore=("client",))
    def lookup(client, query, top_k=5):
        calls.append(query)
        return {"query": query, "top_k": top_k}

    assert lookup(object(), "revenue") == {"query": "revenue", "top_k": 5}
    assert lookup(object(), "revenue") == {"query": "revenue", "top_k": 5}
    assert lookup(object(), query="revenue", top_k=5) == {"query": "revenue", "top_k": 5}
    assert calls == ["revenue"]

    lookup(object(), "revenue", top_k=10)
    assert calls == ["revenue", "revenue"]  # different arguments, different key

    redis_client.bump_data_version()  # what ingestion does
    lookup(object(), "revenue")
    assert calls == ["revenue", "revenue", "revenue"]


# ---------------------------------------------------------------- layer 1

def eventually(lookup, timeout=2.0):
    """Redis 8 indexes vectors on background worker threads, so a stored
    entry can take a few milliseconds to become searchable."""
    import time
    deadline = time.monotonic() + timeout
    while True:
        result = lookup()
        if result is not None or time.monotonic() > deadline:
            return result
        time.sleep(0.01)


def test_semantic_cache_hits_paraphrase_in_same_scope(redis_conn, fake_embeddings):
    cache = SemanticCache(fake_embeddings)
    original = "What was Apple's revenue in 2024?"
    paraphrase = "What was Apple revenue for 2024?"
    unrelated = "Who is Tesla's CEO?"
    fake_embeddings.aliases[paraphrase] = (original, 0.01)

    assert cache.lookup(original, "Apple", 2024) is None
    cache.store(original, "$391B", "Apple", 2024)

    hit = eventually(lambda: cache.lookup(paraphrase, "Apple", 2024))
    assert hit is not None
    assert hit.answer == "$391B"
    assert hit.matched_question == original
    assert hit.similarity >= 0.95

    assert cache.lookup(unrelated, "Apple", 2024) is None
    assert cache.lookup(original, "Tesla", 2024) is None   # other company
    assert cache.lookup(original, "Apple", 2023) is None   # other year
    assert cache.lookup(original, None, None) is None      # unscoped


def test_semantic_cache_rejects_below_threshold(redis_conn, fake_embeddings):
    cache = SemanticCache(fake_embeddings)
    fake_embeddings.aliases["loosely related"] = ("base question", 0.6)
    cache.store("base question", "answer", "Apple", 2024)
    assert eventually(lambda: cache.lookup("base question", "Apple", 2024)) is not None  # indexed
    assert cache.lookup("loosely related", "Apple", 2024) is None


def test_semantic_cache_invalidated_by_ingestion(redis_conn, fake_embeddings):
    cache = SemanticCache(fake_embeddings)
    cache.store("q", "old answer", "Apple", 2024)
    assert eventually(lambda: cache.lookup("q", "Apple", 2024)).answer == "old answer"
    redis_client.bump_data_version()
    assert cache.lookup("q", "Apple", 2024) is None


# ---------------------------------------------------------------- degradation

def test_caches_pass_through_when_redis_is_down(monkeypatch, fake_embeddings):
    redis_client.reset()
    down = dataclasses.replace(redis_client.settings, redis_url="redis://localhost:1/0")
    monkeypatch.setattr(redis_client, "settings", down)

    calls = []

    @tool_cache("down", ttl_seconds=60)
    def work(x):
        calls.append(x)
        return x

    assert work(1) == 1 and work(1) == 1
    assert calls == [1, 1]

    cached = CachedEmbeddings(fake_embeddings, namespace="m")
    cached.embed_query("a")
    cached.embed_query("a")
    assert fake_embeddings.calls == ["a", "a"]

    semantic = SemanticCache(fake_embeddings)
    semantic.store("q", "a", "Apple", 2024)
    assert semantic.lookup("q", "Apple", 2024) is None
    assert redis_client.stats() == {"redis": "unavailable"}
    redis_client.reset()


# ---------------------------------------------------------------- end to end

def test_chat_route_uses_all_layers(redis_conn, fake_embeddings, monkeypatch):
    from cache.embedding_cache import CachedEmbeddings
    import routes.chat as chat

    embeddings = CachedEmbeddings(fake_embeddings, namespace="e2e")
    monkeypatch.setattr(chat, "get_embeddings", lambda: embeddings)

    searches, llm_calls = [], []

    class FakeSearchClient:
        _index_name = "idx"

        def search(self, search_text, top, filter=None, **kwargs):
            searches.append((search_text, filter))
            return [{"content": "Apple 2024 revenue was $391B."}]

    class FakeStore:
        def __init__(self, **_):
            self.client = FakeSearchClient()

    def fake_llm(system_prompt, user_prompt):
        llm_calls.append(user_prompt)
        assert user_prompt.index("<documents>") < user_prompt.index("User Question:")
        return "Apple's 2024 revenue was $391B."

    monkeypatch.setattr(chat, "AzureAISearchVectorStore", FakeStore)
    monkeypatch.setattr(chat, "get_chat_completion", fake_llm)

    q = "What was Apple's revenue in 2024?"
    paraphrase = "Apple revenue 2024?"
    fake_embeddings.aliases[paraphrase] = (q, 0.01)
    req = chat.ChatRequest(question=q, company="Apple", year=2024)

    first = chat.chat(req)
    assert first["cache"]["semantic_hit"] is False
    assert len(searches) == 1 and len(llm_calls) == 1

    second = chat.chat(chat.ChatRequest(question=paraphrase, company="Apple", year=2024))
    assert second["cache"]["semantic_hit"] is True
    assert second["answer"] == first["answer"]
    assert len(searches) == 1 and len(llm_calls) == 1  # whole pipeline skipped

    # Same question for another company: semantic miss, retrieval runs once,
    # then layer 3 serves the repeated retrieval for a new phrasing.
    chat.chat(chat.ChatRequest(question=q, company="Tesla", year=2024))
    assert len(searches) == 2 and len(llm_calls) == 2

    stats = redis_client.stats()
    assert stats["layers"]["semantic"] == {"hits": 1, "misses": 2}
    assert stats["layers"]["embedding"]["hits"] >= 1
    assert stats["layers"]["tool"]["retrieval_misses"] == 2


def test_kpi_extraction_cached_per_company_year(redis_conn, monkeypatch):
    import rag.kpi_extractor_rag as kpi

    llm_calls = []

    def fake_structured(prompt, response_model, system_prompt):
        llm_calls.append(prompt)
        assert "Extract the following information" in system_prompt  # static prefix
        assert "Extract the following information" not in prompt
        return response_model.model_validate({"Revenue": "391,035"})

    class FakeRetriever:
        def invoke(self, **_):
            from types import SimpleNamespace
            return [SimpleNamespace(page_content="Total net sales 391,035")]

    monkeypatch.setattr(kpi, "get_structured_completion", fake_structured)

    first = kpi.extract_financial_metrics(retriever=FakeRetriever(), company="Apple", year=2024)
    again = kpi.extract_financial_metrics(retriever=FakeRetriever(), company="Apple", year=2024)
    assert first == again and first["revenue"] == "391,035"
    assert len(llm_calls) == 1

    kpi.extract_financial_metrics(retriever=FakeRetriever(), company="Tesla", year=2024)
    assert len(llm_calls) == 2

    redis_client.bump_data_version()  # a new report was ingested
    kpi.extract_financial_metrics(retriever=FakeRetriever(), company="Apple", year=2024)
    assert len(llm_calls) == 3
