"""Four-layer caching stack backed by Redis.

Layer 1  semantic_cache   front door of /api/chat: near-duplicate questions skip the pipeline
Layer 2  prompt cache     Azure OpenAI's automatic prefix caching (see llm/azure_openai.py)
Layer 3  tool_cache       Azure AI Search retrieval and KPI extraction results
Layer 4  embedding_cache  SHA-256 keyed vectors, so no text is embedded twice

See docs/architecture/low-level-architecture/caching.md.
"""
