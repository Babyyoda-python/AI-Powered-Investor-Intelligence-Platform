import uuid

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from types import SimpleNamespace

from cache.config import settings as cache_settings
from cache.tool_cache import tool_cache
from guardrails.inputs import odata_string, validate_company, validate_year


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
        Upload chunks to Azure AI Search.
        """
        documents = []

        # One batched call; vectors already in the embedding cache (layer 4)
        # are not sent to the API again.
        vectors = embeddings.embed_documents(
            [chunk.page_content for chunk in chunks]
        )

        for chunk, vector in zip(chunks, vectors):
            documents.append(
                {
                    "id": str(uuid.uuid4()),
                    "company": company,
                    "year": year,
                    "source_file": source_file,
                    "content": chunk.page_content,
                    "content_vector": vector
                }
            )

        result = self.client.upload_documents(documents)

        uploaded = sum(item.succeeded for item in result)

        print(f"Uploaded {uploaded}/{len(documents)} chunks.")

def _retrieval_ttl() -> int:
    return cache_settings.retrieval_ttl_seconds


@tool_cache("retrieval", ttl_seconds=_retrieval_ttl, ignore=("client",))
def search_chunks(
    client,
    index_name: str,
    query: str,
    company: str | None,
    year: int | None,
    top_k: int
) -> list[str]:
    """Run an Azure AI Search query and return chunk texts.

    Cached in Redis (layer 3), keyed on index, query, filters and top_k.
    """
    filter_expr = None
    if company and year:
        # Guardrail: validate, then quote with OData escaping, so user input
        # can never change the filter's meaning (filter injection).
        company = validate_company(company)
        year = validate_year(year)
        filter_expr = (
            f"company eq {odata_string(company)} "
            f"and year eq {odata_string(year)}"
        )
    results = (
        client.search(
            search_text=query,
            top=top_k,
            filter=filter_expr
        )
        if filter_expr
        else client.search(
            search_text=query,
            top=top_k
        )
    )
    return [result.get("content", "") for result in results]


class Retriever:
    """Simple wrapper around Azure Search client for retrieving relevant chunks.
    Used by both the chat endpoint and the KPI extractor.
    """
    def __init__(self, client):
        self.client = client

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
        contents = search_chunks(
            self.client,
            index_name=getattr(self.client, "_index_name", ""),
            query=query,
            company=company,
            year=year,
            top_k=top_k
        )
        return [SimpleNamespace(page_content=content) for content in contents]
