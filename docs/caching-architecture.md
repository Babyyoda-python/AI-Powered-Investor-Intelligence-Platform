# Caching Architecture: four-layer Redis caching stack

The platform caches at four levels so that repeated questions, repeated
retrievals and repeated embeddings do not pay for Azure OpenAI and Azure AI
Search calls again. Layers 1, 3 and 4 live in one Redis 8 instance (its query
engine provides the vector search for the semantic cache); layer 2 is the
provider-side prompt cache in Azure OpenAI.

The app has no LangGraph graph: `/api/chat` is a single
retrieve → prompt → LLM function. The four layers map onto it as follows.

## Request flow

```mermaid
flowchart TD
    U[User question<br/>POST /api/chat] --> E4{{"Layer 4: embedding cache<br/>SHA-256(text) → vector"}}
    E4 -->|miss| EMB[Azure OpenAI<br/>embeddings]
    E4 --> L1{"Layer 1: semantic cache<br/>KNN in Redis vector index<br/>same company / year / data version"}
    L1 -->|similarity ≥ 0.95| HIT[Return cached answer<br/>no retrieval, no LLM call]
    L1 -->|miss| L3{"Layer 3: tool cache<br/>hash(index, query, filters, top_k)"}
    L3 -->|miss| AIS[Azure AI Search]
    L3 --> P["Prompt: static system message<br/>→ context → question"]
    P --> L2[["Layer 2: Azure OpenAI prompt cache<br/>automatic, prefixes ≥ 1,024 tokens"]]
    L2 --> A[Answer]
    A -->|store| L1
    A --> U2[Response]

    subgraph Ingestion [POST /api/upload, ingestion/ingest_documents.py]
        PDF[PDF] --> MD[Markdown] --> CH[Semantic chunker]
        CH --> E4b{{Layer 4: embedding cache}}
        E4b --> UP[Upload chunks to Azure AI Search]
        UP --> V[Bump data version<br/>invalidates layers 1 and 3]
        V --> KPI{"Layer 3: KPI extraction cache<br/>per company / year"}
        KPI -->|miss| LLM2[Azure OpenAI structured output] --> PG[(PostgreSQL)]
    end
```

## The layers

| # | Layer | Where | Key | Default TTL | Saves |
|---|---|---|---|---|---|
| 1 | Semantic cache | `cache/semantic_cache.py`, front of `routes/chat.py` | Question embedding, scoped by company + year + data version | 7 days | The whole pipeline: retrieval and the chat LLM call |
| 2 | Prompt cache | Azure OpenAI; prompt order set in `llm/azure_openai.py`, `routes/chat.py`, `rag/kpi_extractor_rag.py` | Identical prompt prefix (provider-managed) | Provider-managed (minutes) | Discounted, faster input tokens |
| 3 | Tool output cache | `cache/tool_cache.py` on `search_chunks` (`vectorstore/azure_ai_search.py`) and `extract_financial_metrics` (`rag/kpi_extractor_rag.py`) | SHA-256 of arguments + data version | Retrieval 1 day, KPIs 30 days | Azure AI Search queries and KPI extraction LLM calls |
| 4 | Embedding cache | `cache/embedding_cache.py`, via `llm/embeddings.py` | SHA-256 of text, namespaced by embedding deployment | 30 days | Embedding API calls in chunking, upload and chat |

### Layer 1: semantic cache

* Each answered question is stored as a Redis hash with its embedding in an
  HNSW cosine index (`<prefix>:idx:sem:<dims>`).
* A new question is embedded (through layer 4) and the nearest stored
  question **in the same scope** is fetched. If cosine similarity is at least
  `SEMANTIC_CACHE_THRESHOLD` (0.95), its answer is returned with
  `"cache": {"semantic_hit": true, "matched_question": ..., "similarity": ...}`.
* The scope is a hash of company, year and the data version, so an Apple 2024
  answer is never returned for Tesla or for 2023, and answers from before a
  new report was ingested stop matching.
* 0.95 is deliberately strict: in financial Q&A, "revenue" and "net income"
  questions can be close in embedding space. Lower it only after checking
  real traffic.

### Layer 2: prompt cache (Azure OpenAI)

Azure OpenAI caches prompt prefixes automatically for supported models once a
prompt is at least 1,024 tokens. Only an identical prefix matches, so every
prompt is now ordered:

1. Static system message (identical on every call)
2. Retrieved context (identical for repeated retrievals, thanks to layer 3)
3. The request-specific part (question, or company and year)

Before this change the chat prompt put everything in one user message and the
KPI prompt put company and year before the instructions, which broke the shared
prefix. Cached-token counts from `usage.prompt_tokens_details.cached_tokens`
are recorded in `/api/cache/stats` under `prompt`.

Optional: set `PROMPT_CACHE_KEY` to send OpenAI's `prompt_cache_key` routing
hint. It is off by default because not every Azure API version accepts it.

### Layer 3: tool output cache

`@tool_cache(name, ttl)` hashes the function's arguments (clients excluded)
and stores the JSON result. Applied to:

* `search_chunks`: Azure AI Search queries, used by chat and KPI extraction.
* `extract_financial_metrics`: the RAG KPI extraction per company and year.

### Layer 4: embedding cache

`CachedEmbeddings` wraps `AzureOpenAIEmbeddings` (the same idea as LangChain's
`CacheBackedEmbeddings` + `RedisStore`). Texts are hashed with SHA-256,
vectors stored as float32 bytes, batches deduplicated and fetched with one
`MGET`. Chunk upload now embeds in one batch instead of one call per chunk.

## Invalidation

Ingesting a document calls `bump_data_version()` after the chunks are
uploaded and before KPI extraction. The data version is part of every layer 1
scope and layer 3 key, so all cached answers and tool results from before the
ingestion miss from then on and expire on their own TTL. Layer 4 needs no
invalidation: a text always has the same embedding for a given model.

## Failure behaviour

Redis is optional. If it is disabled (`CACHE_ENABLED=false`) or unreachable,
every layer passes straight through to Azure, and the app retries the
connection every 30 seconds. `/health` reports `"cache": "connected" |
"unavailable" | "disabled"` without failing the health check.

## Deployment

* **AKS**: `k8s/redis.yaml` runs `redis:8` with a ClusterIP service `redis`;
  the app gets `REDIS_URL=redis://redis:6379/0`. The deploy workflow applies
  it before the app. No persistence (it is a cache), 256 MB limit with
  `volatile-lru` eviction: every cache entry has a TTL, the data-version
  counter does not, so memory pressure can never reset it.
* **Local**: `docker compose up -d redis`.
* Redis must use **database 0**: the query engine cannot create indexes in
  other databases.
* Managed alternative: Azure Managed Redis or Redis Cloud (with the query
  engine / RediSearch module) by changing `REDIS_URL` only.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CACHE_ENABLED` | `true` | Master switch for all Redis layers |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection (db 0) |
| `CACHE_KEY_PREFIX` | `invint` | Namespace for all keys and indexes |
| `SEMANTIC_CACHE_ENABLED` | `true` | Layer 1 on/off |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | Cosine similarity needed for a hit |
| `SEMANTIC_CACHE_TTL_SECONDS` | `604800` (7 days) | Answer lifetime |
| `PROMPT_CACHE_KEY` | empty (not sent) | Layer 2 routing hint |
| `TOOL_CACHE_ENABLED` | `true` | Layer 3 on/off |
| `RETRIEVAL_CACHE_TTL_SECONDS` | `86400` (1 day) | Search result lifetime |
| `KPI_CACHE_TTL_SECONDS` | `2592000` (30 days) | KPI extraction lifetime |
| `EMBEDDING_CACHE_ENABLED` | `true` | Layer 4 on/off |
| `EMBEDDING_CACHE_TTL_SECONDS` | `2592000` (30 days) | Vector lifetime |

## Monitoring

`GET /api/cache/stats` returns hit and miss counters per layer and the current
data version, for example:

```json
{
  "redis": "connected",
  "data_version": 3,
  "layers": {
    "semantic": {"hits": 41, "misses": 120},
    "prompt": {"prompt_tokens": 512000, "cached_tokens": 230400},
    "tool": {"retrieval_hits": 60, "retrieval_misses": 80, "kpi_hits": 2, "kpi_misses": 3},
    "embedding": {"hits": 3900, "misses": 1250}
  }
}
```

## Tests

`tests/test_caching.py` runs against a real Redis 8 (the semantic cache needs
the query engine) with fake embeddings and a mocked LLM and search client:

```bash
docker compose up -d redis
uv pip install -r requirements-dev.txt
python -m pytest tests
```

The tests are skipped when no Redis is reachable.
