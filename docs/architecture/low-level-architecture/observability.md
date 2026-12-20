# Observability (principle 4): low-level design

Goal: for any request, see what happened, how long each step took, what it
cost, and which prompt, model and data produced the answer.

Code: [`observability/`](../../../observability/) · Tests:
[`tests/test_observability.py`](../../../tests/test_observability.py)

## One trace per request

```mermaid
flowchart TB
    R["POST /api/chat (server span)<br/>company, year, question size + fingerprint,<br/>prompt / data / app version, semantic_hit,<br/>request cost, X-Trace-Id"]
    R --> P["pii.detect<br/>+ HTTP span to Azure AI Language"]
    R --> E1(["events: semantic.hits / misses,<br/>guardrails.pii_redacted, ..."])
    R --> RT["retrieval<br/>chunks, context size"]
    RT --> S["search<br/>mode, top_k, filters, results"]
    S --> H1["HTTP spans: embeddings,<br/>Azure AI Search"]
    R --> L["chat &lt;deployment&gt;<br/>gen_ai.* tokens, cached tokens,<br/>model, finish reason, cost, prompt version"]
    L --> H2["HTTP span: Azure OpenAI"]
```

* **Exporter:** the Azure Monitor OpenTelemetry distro (GA) sends traces,
  metrics and logs to **Application Insights**. It also instruments FastAPI
  (the server span) and the HTTP clients, so every Azure OpenAI, AI Search
  and Language call shows up as a dependency with its duration and status.
* **Our spans:** `retrieval`, `search`, `chat <deployment>` (one per model
  call), `pii.detect`, `kpi.extract`, `ingest.document`.
* **Events:** every cache, retrieval and guardrail outcome that
  `/api/cache/stats` counts (`semantic.hits`, `tool.retrieval_misses`,
  `guardrails.prompt_blocked`, `retrieval.hybrid_fallback`, …) is also an
  event on the request's span. The hook is in `redis_client.record`, so
  there is one place to add new ones.
* **Correlation:**
  * Every response has an `X-Trace-Id` header.
  * A 500's error ID is on its span (`invint.error_id`), so the ID a user
    reports finds the whole trace.
  * Logs from the `invint.*` loggers carry the trace ID.
* **Off by default:** with no connection string, OpenTelemetry is a no-op.
  `OTEL_CONSOLE_EXPORTER=true` prints spans locally.

### What is recorded

| Signal | Attribute / metric |
|---|---|
| Latency | Span durations (server, each step, each dependency) |
| Tokens | `gen_ai.usage.input_tokens`, `output_tokens`, `cache_read.input_tokens`; metric `invint.llm.tokens` by type |
| Cost | `invint.llm.cost_usd` per call, `invint.request.cost_usd` per request; metric `invint.llm.cost` |
| Versions | `service.version` (git commit), `invint.prompt.version` (hash of the system prompt), `gen_ai.request.model` (deployment), `gen_ai.response.model` (model version), `invint.data.version` (bumped on every ingestion) |
| Retrieval | Search mode, top-k, filters, semantic ranker on/off, results, chunks and context size |
| Caching | Semantic hit/miss per request; tool and embedding cache events |
| Guardrails | Content filter blocks, PII redactions, PII service failures |
| Errors | Exceptions on spans; error ID |

**Privacy:** no question or answer text, no document text and no PII goes
into telemetry. Questions are recorded as length plus a 12-character hash,
so repeats can be spotted without storing them. A test checks this.

### Cost

Tokens are always recorded. Cost needs the deployment's prices, which
depend on model, region and agreement, so none are built in:

| Variable | Example (check your model's price) |
|---|---|
| `LLM_PRICE_INPUT_PER_1M` | USD per million input tokens |
| `LLM_PRICE_CACHED_INPUT_PER_1M` | USD per million cached input tokens (defaults to the input price) |
| `LLM_PRICE_OUTPUT_PER_1M` | USD per million output tokens |

Cost = uncached input × input price + cached input × cached price +
output × output price. Filtered (content-safety) requests are billed by
Azure too, and their tokens are recorded when the response has usage.

## Infrastructure (no manual steps)

The manual deploy workflow runs `infra/monitoring/ensure-app-insights.sh`:

* creates, or reuses, a Log Analytics workspace and a workspace-based
  Application Insights resource next to the Azure OpenAI account;
* caps workspace ingestion at **0.15 GB/day** (about 4.5 GB a month, under
  the 5 GB a month Log Analytics does not charge for), with 30 days of
  retention;
* puts `APPLICATIONINSIGHTS_CONNECTION_STRING` into the Kubernetes secret.

The image is built with `APP_VERSION` set to the commit, which appears on
every trace and in `/health`.

## Queries (Application Insights → Logs)

```kusto
// Chat latency percentiles per hour
requests
| where name has "/api/chat"
| summarize p50 = percentile(duration, 50), p95 = percentile(duration, 95),
            p99 = percentile(duration, 99), count() by bin(timestamp, 1h)

// Cost and tokens per day, by deployment
dependencies
| where isnotempty(customDimensions["gen_ai.usage.input_tokens"])
| extend model = tostring(customDimensions["gen_ai.request.model"]),
         input = toint(customDimensions["gen_ai.usage.input_tokens"]),
         cached = toint(customDimensions["gen_ai.usage.cache_read.input_tokens"]),
         output = toint(customDimensions["gen_ai.usage.output_tokens"]),
         cost = todouble(customDimensions["invint.llm.cost_usd"])
| summarize sum(input), sum(cached), sum(output), sum(cost) by bin(timestamp, 1d), model

// Average cost per chat request
requests
| where name has "/api/chat"
| summarize avg(todouble(customDimensions["invint.request.cost_usd"])) by bin(timestamp, 1d)

// Semantic cache hit rate
requests
| where name has "/api/chat"
| summarize hit_rate = avg(iif(tostring(customDimensions["invint.cache.semantic_hit"]) =~ "true", 1.0, 0.0))
  by bin(timestamp, 1d)

// Guardrail outcomes
traces
| where message startswith "guardrails."
| summarize count() by message, bin(timestamp, 1d)

// Which prompt / data / app version answered (compare before and after a change)
requests
| where name has "/api/chat"
| summarize count(), p95 = percentile(duration, 95)
  by prompt = tostring(customDimensions["invint.prompt.version"]),
     data = tostring(customDimensions["invint.data.version"]),
     app = application_Version

// From an error ID a user reports to the full trace
let op = toscalar(union requests, dependencies
  | where customDimensions["invint.error_id"] == "<error id>" | project operation_Id);
union requests, dependencies, traces, exceptions
| where operation_Id == op
| order by timestamp asc
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | set by the deploy workflow | Turns on export to Application Insights |
| `OTEL_CONSOLE_EXPORTER` | off | Print spans locally |
| `APP_VERSION` | `dev` (commit in the image) | `service.version` on every span |
| `LLM_PRICE_*_PER_1M` | unset | Prices for cost; see above |
| `MONITORING_DAILY_CAP_GB`, `MONITORING_RETENTION_DAYS` | `0.15`, `30` | Workspace limits, used by the infra script |
| `OTEL_TRACES_SAMPLER_ARG` | all requests | Sampling ratio for the Azure Monitor distro, if volume grows |

## Next steps

| Step | Why it waits |
|---|---|
| Workbook / dashboard in Application Insights from the queries above | After the first deploy, once real data is there |
| Chunk IDs and search scores on the `search` span | Retrieval returns text only; needs a small change to return metadata |
| Alerts (p95 latency, error rate, daily cost) | Needs a baseline |
| Link feedback (👍 👎) to the trace ID | Principle 6 |
