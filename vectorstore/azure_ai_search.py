import hashlib
import logging
import os

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from types import SimpleNamespace

from cache import redis_client
from cache.config import settings as cache_settings
from cache.tool_cache import tool_cache
from observability.tracing import set_attributes, span
from guardrails.inputs import InputRejected, odata_string, validate_company, validate_year

logger = logging.getLogger(__name__)

VECTOR_FIELD = "content_vector"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# Retrieval settings (principle 1: RAG). All optional.
#   SEARCH_MODE            "hybrid" (keyword + vector, default) or "keyword"
#   SEARCH_VECTOR_K        nearest neighbours fed into the hybrid fusion
#   SEARCH_SEMANTIC_CONFIG name of a semantic configuration on the index;
#                          set it to re-rank results with Azure's semantic
#                          ranker (GA, billed per query beyond the free plan)
def search_mode() -> str:
    return os.getenv("SEARCH_MODE", "hybrid").strip().lower()


def semantic_config() -> str:
    return os.getenv("SEARCH_SEMANTIC_CONFIG", "").strip()


def chunk_id(source_file: str, index: int) -> str:
    """Stable document key: the same chunk of the same file always gets the
    same ID, so re-ingesting a report overwrites it instead of duplicating it."""
    return hashlib.sha256(f"{source_file}|{index}".encode()).hexdigest()[:40]


def build_filter(company: str | None, year: int | str | None) -> str | None:
    """OData filter for any combination of company and year.

    Guardrail: values are validated, then quoted with OData escaping, so user
    input can never change the filter's meaning (filter injection).
    """
    company = validate_company(company)
    year = validate_year(year)
    clauses = []
    if company:
        clauses.append(f"company eq {odata_string(company)}")
    if year:
        clauses.append(f"year eq {odata_string(year)}")
    return " and ".join(clauses) or None


class AzureAISearchVectorStore:
    """Azure AI Search vector store."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        index_name: str
    ) -> None:
        self.client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=AzureKeyCredential(api_key)
        )

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str
    ) -> None:
        """
        Upload chunks to Azure AI Search, replacing an earlier version of the
        same report.

        Chunk IDs are derived from the file name and position, so a re-upload
        overwrites existing chunks; chunks the new version no longer has are
        deleted afterwards. Uploading first and deleting after means search
        never sees an empty report in between.
        """
        # One batched call; vectors already in the embedding cache (layer 4)
        # are not sent to the API again.
        vectors = embeddings.embed_documents(
            [chunk.page_content for chunk in chunks]
        )

        documents = [
            {
                "id": chunk_id(source_file, index),
                "company": company,
                "year": year,
                "source_file": source_file,
                "content": chunk.page_content,
                VECTOR_FIELD: vector
            }
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]

        result = self.client.merge_or_upload_documents(documents)
        uploaded = sum(item.succeeded for item in result)
        print(f"Uploaded {uploaded}/{len(documents)} chunks.")

        set_attributes(**{"invint.ingest.chunks_uploaded": uploaded})
        removed = self.remove_stale_chunks(
            company=company,
            year=year,
            keep={document["id"] for document in documents}
        )
        set_attributes(**{"invint.ingest.chunks_removed": removed})
        if removed:
            print(f"Removed {removed} chunks left from an earlier version.")

    def remove_stale_chunks(self, company: str, year: str, keep: set[str]) -> int:
        """Delete this company/year's chunks whose IDs are not in `keep`.

        Upload names are YYYY_Company.pdf, so company + year identify one
        report. This also clears chunks stored with random IDs before
        IDs were made deterministic.
        """
        # Both are required: a filter on company alone would match the
        # company's other years and delete them.
        try:
            if not (validate_company(company) and validate_year(year)):
                return 0
        except InputRejected:
            logger.warning("Not removing stale chunks: unusable company/year %r/%r", company, year)
            return 0
        filter_expr = build_filter(company, year)
        stale = [
            {"id": hit["id"]}
            for hit in self.client.search(search_text="*", filter=filter_expr, select=["id"])
            if hit["id"] not in keep
        ]
        for start in range(0, len(stale), 1000):
            self.client.delete_documents(stale[start:start + 1000])
        return len(stale)


def _retrieval_ttl() -> int:
    return cache_settings.retrieval_ttl_seconds


def _hits(results) -> list[str]:
    contents, seen = [], set()
    for result in results:
        content = result.get("content", "")
        if content and content not in seen:
            seen.add(content)
            contents.append(content)
    return contents


@tool_cache("retrieval", ttl_seconds=_retrieval_ttl, ignore=("client", "embeddings"))
def search_chunks(
    client,
    index_name: str,
    query: str,
    company: str | None,
    year: int | None,
    top_k: int,
    mode: str = "keyword",
    semantic_configuration: str = "",
    embeddings=None
) -> list[str]:
    """Run an Azure AI Search query and return chunk texts.

    keyword  BM25 full-text search only (the original behaviour).
    hybrid   full-text and vector search in one request; Azure merges the
             two rankings with Reciprocal Rank Fusion. Finds passages that
             use different words from the question ("sales" vs "revenue")
             while keeping exact matches for figures and names.
    semantic_configuration, if given, re-ranks the merged results with the
    semantic ranker.

    Cached in Redis (layer 3), keyed on index, query, filters, top_k and
    the retrieval settings.
    """
    params = {
        "search_text": query,
        "top": top_k,
        "filter": build_filter(company, year),
    }
    if semantic_configuration:
        params["query_type"] = "semantic"
        params["semantic_configuration_name"] = semantic_configuration

    if mode == "hybrid" and embeddings is not None:
        vector_query = VectorizedQuery(
            vector=embeddings.embed_query(query),
            k_nearest_neighbors=max(top_k, _env_int("SEARCH_VECTOR_K", 50)),
            fields=VECTOR_FIELD
        )
        try:
            return _hits(client.search(vector_queries=[vector_query], **params))
        except HttpResponseError as exc:
            # e.g. the index has no vector profile on content_vector: keep
            # answering with keyword search rather than failing the request.
            logger.warning("Hybrid search failed, falling back to keyword search: %s", exc)
            redis_client.record("retrieval", "hybrid_fallback")

    return _hits(client.search(**params))


class Retriever:
    """Simple wrapper around Azure Search client for retrieving relevant chunks.
    Used by both the chat endpoint and the KPI extractor.
    """
    def __init__(self, client, embeddings=None):
        self.client = client
        self._embeddings = embeddings

    @property
    def embeddings(self):
        if self._embeddings is None:
            from llm.embeddings import get_embeddings
            self._embeddings = get_embeddings()
        return self._embeddings

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20
    ) -> list:
        """Retrieve relevant chunks from Azure AI Search.
        Returns a list of SimpleNamespace objects with `page_content`.
        """
        mode = search_mode()
        with span("search", **{
            "invint.search.mode": mode,
            "invint.search.top_k": top_k,
            "invint.search.semantic_ranker": bool(semantic_config()),
            "invint.search.filter.company": bool(company),
            "invint.search.filter.year": bool(year),
        }):
            contents = search_chunks(
                self.client,
                index_name=getattr(self.client, "_index_name", ""),
                query=query,
                company=company,
                year=year,
                top_k=top_k,
                mode=mode,
                semantic_configuration=semantic_config(),
                embeddings=self.embeddings if mode == "hybrid" else None
            )
            set_attributes(**{"invint.search.results": len(contents)})
        return [SimpleNamespace(page_content=content) for content in contents]
