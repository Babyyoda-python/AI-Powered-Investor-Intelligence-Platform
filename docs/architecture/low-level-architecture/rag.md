# RAG retrieval (principle 1): low-level design

Goal: give the model the right passages from the right report, and keep the
index in step with the reports that were uploaded.

Code: [`vectorstore/azure_ai_search.py`](../../../vectorstore/azure_ai_search.py),
[`rag/kpi_extractor_rag.py`](../../../rag/kpi_extractor_rag.py),
[`routes/chat.py`](../../../routes/chat.py) · Tests:
[`tests/test_rag.py`](../../../tests/test_rag.py)

## Query path

```mermaid
flowchart LR
    Q[Question] --> E[embed_query<br/>embedding cache]
    Q --> R
    E --> R[Azure AI Search<br/>one request:<br/>BM25 text + vector kNN<br/>merged by RRF]
    F[Filter<br/>company and/or year<br/>validated + OData-quoted] --> R
    R -->|optional| S[Semantic ranker<br/>SEARCH_SEMANTIC_CONFIG]
    R --> D[Dedupe, top k]
    S --> D
    D --> P[Prompt:<br/>triple-quoted &lt;documents&gt;]
```

## Hybrid search

Before: retrieval used `search_text` only (BM25 keywords). Chunks were
embedded at ingestion, but the vectors were never queried.

Now, by default, one Azure AI Search request carries both the text query
and a `VectorizedQuery` on `content_vector`. Azure merges the two rankings
with Reciprocal Rank Fusion:

* Keyword search keeps exact matches: figures, line-item names, tickers.
* Vector search finds passages that say the same thing in other words
  ("net sales" for "revenue", "headwinds" for "risks").

The question's embedding comes through the embedding cache (layer 4), so a
repeated question is not embedded twice. Hybrid search is generally
available in Azure AI Search and has no extra charge.

The index definition (`vectorstore/create_index.py`) already gives
`content_vector` an HNSW vector profile (1,536 dimensions), so the vector
query works on an index created by that script. If the index ever rejects
the vector query, the request is retried as keyword search, logged, and
counted as `retrieval.hybrid_fallback`. Retrieval degrades; it does not fail.

### Semantic ranker (opt-in)

Setting `SEARCH_SEMANTIC_CONFIG` to the name of a semantic configuration on
the index re-ranks the merged results with Azure's semantic ranker. The
index script defines no semantic configuration yet; one would be added to
`create_index.py` at the same time. It is
GA, but it needs the Basic tier or higher and is billed per query beyond the
free monthly allowance, so it is **off by default**. Turn it on once evals
show the gain is worth the cost.

## Filters

Company and year now filter independently: company only, year only, both,
or neither. Before, a filter applied only when both were given, so asking
about "Apple" searched every company's reports. Values still go through the
input guardrails and OData quoting (filter injection stays closed).

## Context size

| Caller | Queries | Chunks |
|---|---|---|
| Chat | 1 | `CHAT_TOP_K`, default 10 (was 20) |
| KPI extraction | 5, one per source: income statement, balance sheet, cash flow, risk factors, growth drivers | 6 each, duplicates removed (≤ 30) |

A single broad KPI query mostly returned whichever section matched best.
Per-section queries give each statement its own share of the context. Each
query is cached (layer 3), and the whole extraction is cached per
company/year.

## Re-ingestion: replace, don't duplicate

Before: every chunk got a random UUID, so uploading a report again added a
second copy, and both versions were retrieved.

Now:

1. **Stable IDs.** `id = sha256(source_file | chunk position)`, so the
   same chunk of the same file always has the same key.
2. **Upload first** with `merge_or_upload_documents`. Re-uploaded chunks
   overwrite their earlier version.
3. **Then delete leftovers.** Every chunk for that company and year whose
   ID is not in the new upload is deleted. This also clears chunks from
   before this change (random IDs).

Uploading before deleting means search never sees a missing report.
Upload names are `YYYY_Company.pdf` (upload guardrail), so company + year
identifies one report. Leftovers are only deleted when both are known, so
a malformed name can never delete another year's chunks.

The data version is bumped after ingestion, so cached answers and
retrievals for the old version are not served (see [caching](caching.md)).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SEARCH_MODE` | `hybrid` | `hybrid` or `keyword` |
| `SEARCH_VECTOR_K` | `50` | Nearest neighbours fed into the fusion |
| `SEARCH_SEMANTIC_CONFIG` | empty (off) | Semantic configuration name; enables the semantic ranker |
| `CHAT_TOP_K` | `10` | Chunks in the chat prompt |

## Next steps

| Step | Why it waits |
|---|---|
| Tune `CHAT_TOP_K`, `SEARCH_VECTOR_K` and semantic ranker on/off | Needs the eval set (principle 3) to measure retrieval hit rate and answer quality |
| Return sources (file, page) with chat answers | Pairs with the grounding check in evals and with the dashboard |
| Semantic configuration in `create_index.py` | Only if evals justify the semantic ranker's cost |
