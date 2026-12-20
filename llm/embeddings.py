import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings

from cache.embedding_cache import CachedEmbeddings

load_dotenv()


@lru_cache(maxsize=1)
def get_embeddings() -> CachedEmbeddings:
    """
    Azure OpenAI embeddings wrapped in the Redis embedding cache (layer 4).

    Used by ingestion, the semantic chunker, Azure AI Search uploads and the
    semantic cache, so the same text is only ever sent to the API once.
    """
    deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    embeddings = AzureOpenAIEmbeddings(
        model=deployment,
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION")
    )
    return CachedEmbeddings(embeddings, namespace=deployment or "default")
