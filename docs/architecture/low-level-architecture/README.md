# Low-Level Architecture

Detailed designs that implement the principles in
[`../high-level-architecture/`](../high-level-architecture/).

| Document | Principle | Status |
|---|---|---|
| [`rag.md`](rag.md) | 1 · RAG | Hybrid search, independent filters, replace-on-reingest; tuning waits for evals |
| [`evals.md`](evals.md) | 3 · Evals | Harness, golden data and graders built; first baseline run pending |
| [`observability.md`](observability.md) | 4 · Observability | Tracing, tokens, cost, versions; Application Insights created by the deploy workflow |
| [`caching.md`](caching.md) | 5 · Caching | Implemented |
| [`guardrails.md`](guardrails.md) | 7 · Guardrails | Input, upload, output and error guardrails, plus the Azure AI Foundry deployment guardrail and PII redaction (GA only); authentication next |

## Diagrams

| File | Open with | Shows |
|---|---|---|
| [`diagrams/Physical-architecture.drawio`](diagrams/Physical-architecture.drawio) | [draw.io](https://app.diagrams.net) | Azure deployment: AKS (app + Redis), PostgreSQL, AI Search, OpenAI |
| [`diagrams/Logical Arch & Notes.excalidraw`](<diagrams/Logical Arch & Notes.excalidraw>) | [Excalidraw](https://excalidraw.com) | Logical data flow (ingestion, RAG, KPI extraction, caching) and design notes |

New low-level designs (guardrails, RAG retrieval, evals, observability,
feedback) are added here as each principle is implemented.
