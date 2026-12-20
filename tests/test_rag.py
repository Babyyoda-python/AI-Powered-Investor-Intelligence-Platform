"""Retrieval quality (principle 1): hybrid search, filters, re-ingestion."""

from types import SimpleNamespace

import pytest
from azure.core.exceptions import HttpResponseError

import vectorstore.azure_ai_search as search
from guardrails.inputs import InputRejected


class FakeEmbeddings:
    def __init__(self):
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts):
        return [[float(len(t)), 0.0, 1.0] for t in texts]


class FakeSearchClient:
    """Records search calls; holds an in-memory index for upload/delete."""

    _index_name = "idx"

    def __init__(self, hits=None, fail_vector=False):
        self.calls = []
        self.hits = hits if hits is not None else [{"content": "a"}, {"content": "b"}]
        self.fail_vector = fail_vector
        self.index = {}

    def search(self, search_text, **kwargs):
        self.calls.append({"search_text": search_text, **kwargs})
        if kwargs.get("vector_queries") and self.fail_vector:
            raise HttpResponseError(message="content_vector is not a vector field")
        if kwargs.get("select") == ["id"]:
            wanted = kwargs.get("filter")
            return [
                {"id": doc_id} for doc_id, doc in self.index.items()
                if wanted == f"company eq '{doc['company']}' and year eq '{doc['year']}'"
            ]
        return self.hits

    def merge_or_upload_documents(self, documents):
        for document in documents:
            self.index[document["id"]] = document
        return [SimpleNamespace(succeeded=True) for _ in documents]

    def delete_documents(self, documents):
        for document in documents:
            self.index.pop(document["id"], None)


def run(client, **kwargs):
    """Call search_chunks without the Redis cache."""
    params = {"index_name": "idx", "query": "revenue", "company": None,
              "year": None, "top_k": 5}
    params.update(kwargs)
    return search.search_chunks.__wrapped__(client, **params)


# ---------------------------------------------------------------- filters

@pytest.mark.parametrize("company, year, expected", [
    (None, None, None),
    ("Apple", None, "company eq 'Apple'"),
    (None, 2024, "year eq '2024'"),
    ("Apple", "2024", "company eq 'Apple' and year eq '2024'"),
    ("   ", 2024, "year eq '2024'"),
])
def test_filters_work_on_their_own(company, year, expected):
    assert search.build_filter(company, year) == expected


def test_filter_values_are_still_validated():
    assert search.build_filter("O'Neil", None) == "company eq 'O''Neil'"
    with pytest.raises(InputRejected):
        search.build_filter("x') or (1 eq 1", None)


# ---------------------------------------------------------------- search modes

def test_hybrid_sends_text_and_vector_in_one_request():
    client, embeddings = FakeSearchClient(), FakeEmbeddings()
    assert run(client, mode="hybrid", embeddings=embeddings, company="Apple") == ["a", "b"]
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["search_text"] == "revenue"
    assert call["filter"] == "company eq 'Apple'"
    (vector_query,) = call["vector_queries"]
    assert vector_query.fields == "content_vector"
    assert vector_query.k_nearest_neighbors >= 5
    assert embeddings.queries == ["revenue"]
    assert "query_type" not in call


def test_keyword_mode_sends_no_vector():
    client = FakeSearchClient()
    run(client, mode="keyword", embeddings=FakeEmbeddings())
    assert "vector_queries" not in client.calls[0]


def test_semantic_ranker_is_opt_in():
    client = FakeSearchClient()
    run(client, mode="hybrid", embeddings=FakeEmbeddings(), semantic_configuration="default")
    assert client.calls[0]["query_type"] == "semantic"
    assert client.calls[0]["semantic_configuration_name"] == "default"


def test_hybrid_falls_back_to_keyword_when_index_has_no_vectors():
    client = FakeSearchClient(fail_vector=True)
    assert run(client, mode="hybrid", embeddings=FakeEmbeddings()) == ["a", "b"]
    assert len(client.calls) == 2
    assert "vector_queries" not in client.calls[1]


def test_duplicate_and_empty_chunks_are_dropped():
    client = FakeSearchClient(hits=[{"content": "a"}, {"content": ""}, {"content": "a"}, {"content": "b"}])
    assert run(client) == ["a", "b"]


def test_retriever_uses_environment_settings(monkeypatch):
    monkeypatch.setenv("SEARCH_MODE", "keyword")
    monkeypatch.setattr(search, "search_chunks", lambda *a, **kw: kw.update(called=True) or [kw["mode"]])
    retriever = search.Retriever(FakeSearchClient(), embeddings=FakeEmbeddings())
    assert [d.page_content for d in retriever.invoke("q")] == ["keyword"]


# ---------------------------------------------------------------- re-ingestion

def _store(client):
    store = search.AzureAISearchVectorStore.__new__(search.AzureAISearchVectorStore)
    store.client = client
    return store


def _chunks(*texts):
    return [SimpleNamespace(page_content=t) for t in texts]


def test_chunk_ids_are_stable_and_key_safe():
    assert search.chunk_id("2024_Apple.pdf", 0) == search.chunk_id("2024_Apple.pdf", 0)
    assert search.chunk_id("2024_Apple.pdf", 0) != search.chunk_id("2024_Apple.pdf", 1)
    assert search.chunk_id("2024_Apple.pdf", 0).isalnum()


def test_reingesting_replaces_chunks_instead_of_duplicating():
    client = FakeSearchClient()
    store = _store(client)
    # A chunk stored earlier with a random ID, plus another year that must stay.
    client.index["old-random-id"] = {"company": "Apple", "year": "2024", "content": "old"}
    client.index["other-year"] = {"company": "Apple", "year": "2023", "content": "2023"}

    store.upload_chunks(_chunks("one", "two", "three"), FakeEmbeddings(), "Apple", "2024", "2024_Apple.pdf")
    assert sorted(d["content"] for d in client.index.values()) == ["2023", "one", "three", "two"]

    store.upload_chunks(_chunks("ONE", "TWO"), FakeEmbeddings(), "Apple", "2024", "2024_Apple.pdf")
    assert sorted(d["content"] for d in client.index.values()) == ["2023", "ONE", "TWO"]


def test_stale_chunks_are_kept_without_a_year():
    client = FakeSearchClient()
    client.index["x"] = {"company": "Apple", "year": "2023", "content": "keep"}
    assert _store(client).remove_stale_chunks("Apple", "", keep=set()) == 0
    assert "x" in client.index


# ---------------------------------------------------------------- KPI context

def test_kpi_context_queries_each_statement_and_dedupes():
    import rag.kpi_extractor_rag as kpi

    calls = []

    class FakeRetriever:
        def invoke(self, query, company, year, top_k):
            calls.append((query, company, year, top_k))
            return _chunks("shared chunk", f"chunk {len(calls)}")

    context = kpi.retrieve_context(FakeRetriever(), "Apple", 2024)
    assert len(calls) == len(kpi.KPI_QUERIES)
    assert all(c[1:] == ("Apple", 2024, kpi.KPI_CHUNKS_PER_QUERY) for c in calls)
    assert context.count("shared chunk") == 1
    assert "chunk 5" in context
