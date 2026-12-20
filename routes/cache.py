from fastapi import APIRouter

from cache import redis_client

router = APIRouter()


@router.get("/cache/stats")
def cache_stats():
    """
    Hit/miss counters for the four cache layers, plus prompt-cache token
    counts reported by Azure OpenAI.
    """
    return redis_client.stats()
