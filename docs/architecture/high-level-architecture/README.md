# High-Level Architecture: AI system principles

The platform is designed around seven principles for production AI systems.
The reference cards are in [`reference/`](reference/) (source: the
"deadlockdreams" series on Instagram, kept here as a design checklist).

| # | Principle | Goal | Decision for this project | Status |
|---|---|---|---|---|
| 1 | [RAG](#1-rag) | Give the LLM the right knowledge at answer time | Core of the platform | 🟡 Partial (hybrid search done; tuning needs evals) |
| 2 | [Fine-tuning](#2-fine-tuning) | Teach the model how to behave | **Not adopted** (see below) | ⛔ Out of scope |
| 3 | [Evals](#3-evals) | Know if the system works; improve it over time | Adopt | 🟡 Harness built; first baseline run pending |
| 4 | [Observability](#4-observability) | Understand what happened; make it debuggable | Adopt | 🟡 Tracing built; not yet running in Azure |
| 5 | [Caching](#5-caching) | Faster and cheaper; avoid repeated work | Adopted | ✅ Done |
| 6 | [User feedback loops](#6-user-feedback-loops) | Learn from real users | Adopt | 🟡 Chat 👍/👎 built; KPI corrections and implicit signals next |
| 7 | [Guardrails](#7-guardrails) | Control what the system may do; protect users and data | Adopt | 🟡 Partial (security gaps fixed; auth next) |

Low-level designs for each principle live in
[`../low-level-architecture/`](../low-level-architecture/).

## Target architecture

```mermaid
flowchart TB
    U[Investor / Analyst] --> IG

    subgraph REQ [Request path]
        direction LR
        IG["7 · Input guardrails<br/>auth, file + input validation,<br/>prompt-injection check"]
        SC{"5 · Semantic<br/>cache"}
        RAG["1 · RAG<br/>hybrid search + rerank<br/>company / year filters"]
        LLM["Azure OpenAI<br/>5 · prompt cache<br/>structured outputs"]
        OG["7 · Output guardrails<br/>schema + grounding check"]
        IG --> SC
        SC -- miss --> RAG --> LLM --> OG
        SC -- hit --> OG
    end

    OG --> R[Answer / KPIs]
    R --> FB

    subgraph LOOP [Improve loop]
        direction LR
        FB["6 · Feedback<br/>👍 👎, corrections"] --> INV[Investigate<br/>via traces] --> EV["3 · Evals<br/>golden KPIs, RAG Q&A,<br/>regression suite in CI"] --> FIX[Fix retrieval /<br/>prompt / data]
    end

    FIX -. improves .-> RAG

    OBS[["4 · Observability: one trace per request; latency, tokens, cost,<br/>retrieval signals, prompt / model / data versions"]]
    REQ -.- OBS
```

---

## 1. RAG

Reference card: [`reference/01-rag.jpg`](reference/01-rag.jpg)

**Doing**

* Ingest and index: PDF → Markdown (PyMuPDF4LLM) → semantic chunking →
  Azure OpenAI embeddings → Azure AI Search, with `company`, `year`,
  `source_file` metadata (`ingestion/`, `vectorstore/`).
* Query and answer: retrieve chunks, build a context prompt, answer with
  Azure OpenAI (`routes/chat.py`); KPI extraction over the same index
  (`rag/kpi_extractor_rag.py`).
* Retrieval (design: [`../low-level-architecture/rag.md`](../low-level-architecture/rag.md)):
  hybrid search (keyword + vector in one request, merged by Azure),
  company and year filters that work on their own, `CHAT_TOP_K` = 10
  chunks for chat, and one focused query per statement for KPI extraction.
* Re-ingestion replaces a report: stable chunk IDs, upload, then delete
  chunks the new version no longer has.

**Not doing yet**

* Semantic ranker: supported but off by default (billed per query beyond
  the free allowance); turn on if evals show the gain.
* Sources (file, page) are not returned with chat answers.
* Retrieval settings are not tuned: that needs the eval set (principle 3).

## 2. Fine-tuning

Reference card: [`reference/02-fine-tuning.jpg`](reference/02-fine-tuning.jpg)

**Decision: not adopted.** Agreed with the cost concern, and the use case
does not need it:

* **What it is:** Azure OpenAI fine-tuning trains a private copy of a base
  model on our examples. It does not retrain the shared model, but we pay for
  the training run and then, on a standard deployment, **an hourly hosting
  charge for the fine-tuned model, even when idle**, on top of usage. Check
  current Azure pricing for the exact rates and tiers. That standing cost is the main
  reason to avoid it for a project at this stage.
* **Wrong tool for our problem:** our knowledge is annual reports that change
  every year. The card's own "common mistake" applies: fine-tuning because the
  model doesn't know changing information; use RAG instead.
* **Behaviour needs are already met:** consistent output format (KPI JSON) is
  handled by structured outputs and Pydantic models; style and tone by the
  system prompt.

**Cheaper alternatives, in order**: better retrieval (section 1), few-shot
examples in the system prompt (they sit in the cached prefix, so they are
cheap), structured outputs. **Revisit only if** evals (section 3) show a
persistent extraction or formatting error that prompts and retrieval cannot
fix; then try LoRA/PEFT-style fine-tuning on a small model, measured against
the eval suite.

## 3. Evals

Reference card: [`reference/03-evals.jpg`](reference/03-evals.jpg)

**Doing** (design: [`../low-level-architecture/evals.md`](../low-level-architecture/evals.md))

* Golden tasks from the three 2024 reports: 18 KPIs (3 reports × 6) and 14
  chat questions (10 regression including 2 unanswerable, 4 capability).
* Code graders (numbers in any format, percentages, refusals, retrieval
  evidence) and an LLM groundedness judge (our own; Azure's is preview).
* Runner with k trials, pass@k and pass^k, per-KPI accuracy, retrieval hit
  rate, a report per run, and a regression gate (≥ 90%).
* Manual GitHub workflow (Actions → Evals).

**Not doing yet**

* No baseline: nothing has run against Azure yet.
* Not run on every PR (needs the baseline, secrets and token budget).
* No human review to calibrate the judge.

**Plan**, using the card's framework:

| Concept | In this project |
|---|---|
| Task | A question or KPI extraction for a company/year, with success criteria |
| Trial / pass@k | Run each task k times; report pass@k and pass^k (LLMs are non-deterministic) |
| Code-based graders | KPI values vs. the figures in the 10-Ks (exact / normalised numeric match), JSON schema validity, retrieved-chunk recall |
| Model-based graders | LLM-as-judge with a rubric for chat answers: grounded in context, correct, says "not enough data" when it should |
| Human graders | Review a sample of hard cases and to calibrate the LLM judge |
| Capability suite | Hard multi-hop questions; drives improvement |
| Regression suite | Known-good KPIs and answers; runs in CI on every PR, should stay near 100% |

Golden data: the three reports in `data/` (Apple, Microsoft, Tesla 2024).

## 4. Observability

Reference card: [`reference/04-observability.jpg`](reference/04-observability.jpg)

**Doing** (design: [`../low-level-architecture/observability.md`](../low-level-architecture/observability.md))

* OpenTelemetry with the Azure Monitor distro (GA), exporting to
  Application Insights: one trace per request, with spans for PII
  detection, retrieval and search, each model call, KPI extraction and
  ingestion, plus every Azure dependency call.
* Recorded: latency of every step, input/output/cached tokens, cost per
  call and per request (once prices are set), prompt version, model
  deployment and version, data version, app version (commit), retrieval
  signals, cache hits, guardrail outcomes, errors.
* `X-Trace-Id` on every response; a 500's error ID is on its trace.
* No question, answer or document text in telemetry.
* The deploy workflow creates Application Insights with a daily ingestion
  cap that keeps it within the free allowance.

**Not doing yet**

* Not running in Azure until the first deploy.
* No workbook or alerts yet (need real data and a baseline).
* Chunk IDs and search scores are not recorded (retrieval returns text only).
* Cost needs the deployment's prices in `LLM_PRICE_*_PER_1M`.

## 5. Caching

Reference card: [`reference/05-caching.jpg`](reference/05-caching.jpg)

**Doing (complete)**: Redis 8 semantic cache, Azure OpenAI prompt caching,
retrieval and KPI result caching, embedding cache. Invalidation, the card's
"hard part", is handled by a data version bumped on every ingest, so cached
answers never outlive the documents they came from (freshness over speed).
Details: [`../low-level-architecture/caching.md`](../low-level-architecture/caching.md).

**Follow-ups tied to other principles**: a 👎 on a cached answer should evict
it (section 6); cache hit rates belong in the observability dashboards
(section 4).

## 6. User feedback loops

Reference card: [`reference/06-user-feedback-loops.jpg`](reference/06-user-feedback-loops.jpg)

**Doing** (design: [`../low-level-architecture/feedback.md`](../low-level-architecture/feedback.md))

* 👍/👎 on every chat answer, with a reason and an optional comment
  (PII-redacted). Stored in PostgreSQL with the question, answer, retrieved
  chunks, trace ID and prompt / data / app versions.
* 👎 evicts the answer from the semantic cache, so it isn't served again.
* Each rating carries the rated answer's trace ID, so Application Insights
  shows exactly how the answer was produced.
* `/api/feedback/summary`: satisfaction, 👎 reasons, and ratings per prompt
  version.
* Close the loop: `evals.feedback_export` turns 👎 answers into draft eval
  cases with a suggested triage (from cache, retrieval / missing data, not
  grounded, check answer). Feedback is not ground truth: a reviewer confirms
  each case and adds the expected facts before it joins the regression suite
  (section 3).

**Next**:

* Corrections on extracted KPIs (feeds the golden KPI set).
* Implicit signals: retries (same question rephrased), abandoned chats.
* Per-user feedback and rate limiting, once authentication is in (section 7).

## 7. Guardrails

Reference card: [`reference/07-guardrails.jpg`](reference/07-guardrails.jpg)

**Doing** (design: [`../low-level-architecture/guardrails.md`](../low-level-architecture/guardrails.md))

* Input validation for questions, company and year, with readable 400 errors.
* Uploads: PDF signature check, size limit, safe `YYYY_Company.pdf` names
  inside the upload folder (path traversal closed), atomic writes.
* Search filters: values validated and OData-quoted (filter injection closed).
* Prompt hardening: retrieved report text is marked as untrusted data.
* Output: extracted KPIs normalised and bounded before saving; model text is
  escaped in the dashboard (stored XSS via a crafted PDF closed).
* Errors: generic message with an error ID; details only in server logs.
* Azure AI Foundry deployment guardrail (GA features only), defined in code:
  harm filters, Prompt Shields for jailbreaks **and** document attacks in
  retrieved text (off by default, enabled by our policy), protected
  material. A block returns a clear 400 instead of a 500. Applied by the
  manual deploy workflow; not yet applied to Azure.
* PII guardrail: emails, phone numbers, account, card and ID numbers are
  redacted from chat questions before caching, search, the model or logs
  (Azure AI Language, GA, Free tier; resource created by the deploy
  workflow). Names, companies and dates are kept.

**Not doing yet**

* No authentication or authorisation on any endpoint, including upload.
* No PII scan of uploaded reports (their names are public; it would use up
  the free quota). Foundry's PII filter is preview and not used.
* No grounding check on chat answers (Foundry groundedness is preview; ours
  comes with evals); no KPI plausibility rules.
* Not using AWS Bedrock Guardrails: Foundry's guardrail runs inside the
  model call with no extra API.

**Plan**:

| Layer | Checks |
|---|---|
| Input | Authentication (Microsoft Entra ID), roles for upload vs. read, PDF-only + size limit + safe filenames, validated company/year, prompt-injection screening (Foundry Prompt Shields, have), PII redaction on questions (Azure AI Language, have) |
| Output | Schema validation (have), grounding check against retrieved chunks (own judge), content safety (Foundry filters, have), generic error messages (have) |
| Business rules | The model never writes data directly: extracted KPIs are validated (types, plausible ranges) before saving; low-confidence extractions are flagged for human review |

Key principle from the card: the model proposes, the application decides.

---

## Suggested order

1. **Guardrails (security gaps)**: upload validation, filter escaping, error
   handling, then authentication. Smallest changes, highest risk.
2. **RAG quality**: hybrid search + reranking, idempotent ingestion.
3. **Evals**: golden KPI suite + RAG Q&A suite, regression suite in CI. Needed
   to prove step 2 helped.
4. **Observability**: tracing, tokens/cost, versions.
5. **Feedback loop**: 👍/👎 linked to traces, feeding evals and cache eviction.
