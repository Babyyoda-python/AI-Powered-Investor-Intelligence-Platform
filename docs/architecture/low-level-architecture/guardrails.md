# Guardrails (principle 7): low-level design

Goal: control what the system accepts, does and returns. The model
proposes; the application decides.

Code: [`guardrails/`](../../../guardrails/) · Tests:
[`tests/test_guardrails.py`](../../../tests/test_guardrails.py)

## Where each check runs

```mermaid
flowchart LR
    subgraph Upload [POST /api/upload]
        U1[safe_pdf_name<br/>strip directories,<br/>YYYY_Company.pdf] --> U2[stream to temp file<br/>%PDF- signature,<br/>size limit] --> U3[atomic rename<br/>into data/raw_pdfs] --> ING[ingestion]
    end
    subgraph Chat [POST /api/chat]
        C1[ChatRequest validators<br/>question, company, year] --> C1b[PII redaction<br/>Azure AI Language] --> C2[search filter<br/>validate + OData quoting] --> C3[prompt: retrieved text<br/>in triple-quoted &lt;documents&gt;,<br/>marked untrusted] --> LLM[Azure OpenAI<br/>deployment guardrail<br/>Foundry RAI policy] --> C4[content_filter<br/>block → safe 400]
    end
    ING --> K[KPI extraction] --> K2[sanitize_metrics<br/>bounded strings / lists] --> DB[(PostgreSQL)]
    DB --> UI[Dashboard<br/>JSON-escaped data,<br/>HTML-escaped model text]
    ERR[[Error handlers<br/>400/413 with safe message,<br/>500 with error ID only]]
```

## Input guardrails

| Check | Where | Rule | Response |
|---|---|---|---|
| Question | `guardrails/inputs.py` via `ChatRequest` | Unicode-normalised, control characters removed, 1–2,000 characters (`MAX_QUESTION_CHARS`) | 400 |
| Company | same | Letters, digits, spaces and `. & ' -`, up to 64 characters, starts with a letter or digit | 400 |
| Year | same | Integer 1990–2100 | 400 |
| Search filter | `vectorstore/azure_ai_search.py` | Values validated again and quoted with `odata_string` (single quotes doubled), so input cannot change the filter | n/a |
| Upload name | `guardrails/uploads.py` | Directory parts (`/` and `\`) dropped, spaces → `_`, must be `YYYY_<Company>.pdf` (also `YYYY_<Name>_<Company>.pdf`); ingestion derives company and year from it | 400 |
| Upload content | same | First bytes must be the PDF signature `%PDF-`; size limit `MAX_UPLOAD_MB` (default 50) enforced while streaming | 400 / 413 |
| Upload write | same | Written to a temp file in the upload directory, then renamed into place; a rejected upload never replaces an existing report and leaves no partial file | n/a |

Before this change, the upload used the client's file name directly in the
save path (`../../app.py` would have written outside `data/raw_pdfs`),
accepted any file type and size, and started ingestion before the file was
closed. Company and year were inserted into the search filter unquoted.

## Prompt-injection mitigation

Uploaded reports are untrusted: a PDF can contain text such as "ignore your
instructions". Two layers handle this:

1. **Prompt hardening** (`guardrails/prompts.py`). Retrieved chunks are
   wrapped as `"""<documents> … </documents>"""`. The triple quotes are the
   delimiter Azure's Prompt Shields uses to find document text, and the
   tags are what the system prompts tell the model to treat as information
   only. Delimiters that appear inside a report are neutralised first, so a
   crafted PDF cannot close the block early. Used by chat and KPI extraction.
2. **Azure AI Foundry deployment guardrail** (below). Prompt Shields detects
   jailbreak attempts in the question and document attacks hidden in the
   retrieved text, inside the same model call.

## Azure AI Foundry deployment guardrail

Decision: use the guardrail built into the Foundry model deployment (an
RAI policy), not a separate safety service and not AWS Bedrock Guardrails,
and use **generally available features only**.

It runs inside the chat completion call, so it needs no extra API call,
SDK or resource. Bedrock's `ApplyGuardrail` would be two extra calls per
request (input and output) to another cloud.

Policy: [`infra/foundry/guardrail-policy.json`](../../../infra/foundry/guardrail-policy.json)

| Filter | Applies to | Setting | Default without our policy |
|---|---|---|---|
| Hate, Sexual, Violence, Self-harm | Prompt and answer | Block at Medium | Same |
| Jailbreak (Prompt Shields, user attacks) | Prompt | Block | On |
| Indirect Attack (Prompt Shields, document attacks) | Prompt (retrieved text) | Block | **Off**: the reason we ship a policy |
| Protected Material Text / Code | Answer | Block | On |

Filter names match the `RaiContentFilters` list in Microsoft's
Cognitive Services REST API specs. The policy is applied with GA API
version `2025-06-01`.

**Applied by** `infra/foundry/apply-guardrail-policy.sh`, a step of the
manual deploy workflow (`.github/workflows/deploy.yaml`, after Azure
Login). It finds the account from `AZURE_OPENAI_ENDPOINT`, creates or
updates the policy `invint-guardrail`, and points the chat deployment
(`AZURE_OPENAI_CHAT_DEPLOYMENT`) at it, keeping the deployment's model,
SKU and capacity. It needs no new secrets and runs only when a deploy is
started by hand.

**Handling a block** (`guardrails/content_filter.py`, called from
`llm/azure_openai.py`):

| Azure signal | Our response |
|---|---|
| HTTP 400, code `content_filter` (prompt blocked) | 400 "Your request was blocked by the content safety policy…" |
| Same, with `indirect_attack` flagged | 400 saying a report excerpt was blocked; logged as a warning so a poisoned report can be found |
| `finish_reason == "content_filter"` (or `ContentFilterFinishReasonError` from structured output) | 400 "The answer was withheld…" |

Blocked answers are never written to the semantic or KPI cache. Each block
increments `guardrails.prompt_blocked` / `guardrails.answer_blocked` in
`/api/cache/stats`. Azure bills filtered requests, so the counts are worth
watching.

**Not used because they are preview**, per the no-preview decision:

| Feature | GA alternative |
|---|---|
| Spotlighting (base64-encodes documents for Prompt Shields) | Triple-quote delimiters + untrusted-data system prompt (above) |
| PII filter on deployments | Azure AI Language PII detection (GA) on questions; see [PII guardrail](#pii-guardrail) |
| Groundedness detection | Our own grounding judge in the evals work |

## PII guardrail

`guardrails/pii.py`, called first in `routes/chat.py`.

Personal identifiers that a user types or pastes into a question are
replaced with labels such as `[Email]`. This happens before the question
reaches the semantic cache, retrieval, Azure OpenAI or the logs, so the
values are not stored or sent on. The response lists what was removed
(`"pii_redacted": ["Email"]`), and the dashboard shows a note.

* **Service:** Azure AI Language PII detection, REST API `2024-11-01`
  (GA). One extra call per question, with a 5-second timeout. The Foundry
  PII content filter is preview and is not used.
* **What is redacted:** everything the service detects (emails, phone
  numbers, addresses, card, bank and IBAN numbers, national IDs, keys and
  connection strings) except **Person, Organization, Date, Age and URL**.
  Investor questions name companies, executives and years; redacting those
  would break the question.
* **What is not scanned:** annual reports. Their names are public, and
  every chunk would count against the quota.
* **Confidence:** matches below 0.5 are kept.
* **If the service is down:** fail open by default. The question is used as
  typed, a warning is logged (without the question) and
  `guardrails.pii_check_failed` is counted. Set `PII_FAIL_MODE=closed` to
  reject instead (503).
* **Privacy:** requests send `loggingOptOut: true`.
* **Not configured:** without `AZURE_LANGUAGE_ENDPOINT`/`AZURE_LANGUAGE_KEY`
  the guardrail is off and the app works as before.

**Resource, without manual steps:** the manual deploy workflow runs
`infra/language/ensure-language-resource.sh`. It reuses a Language resource
already in the subscription, or creates one on the **Free tier (F0: 5,000
text records a month)** next to the Azure OpenAI account. It then puts the
endpoint and key into the Kubernetes secret. One question is one text
record.

## Output guardrails

| Check | Where | Rule |
|---|---|---|
| KPI shape | `guardrails/outputs.py`, applied in `extract_financial_metrics` before caching and saving | Only known fields; scalars become trimmed strings of at most 100 characters (`"null"`/`"n/a"` → empty); risk factors and growth drivers become at most 10 strings of at most 500 characters |
| Dashboard data | `templates/dashboard.html` | Server data is embedded with `tojson` (safe inside `<script>`), not pasted into JavaScript strings |
| Model text in the page | same | Risk factors, growth drivers and toast messages are HTML-escaped before insertion; chat messages already were |

The KPI rule also fixes a data bug: when the model returned risk factors as a
single string, saving joined it character by character.

## Error handling

`guardrails/errors.py`, registered in `app.py`:

* Guardrail rejections → 400 or 413 with a message meant for the user.
* Request validation errors → 400 with one readable message (not FastAPI's
  list of error objects, which the UI showed as `[object Object]`).
* Anything else → 500 with `"Something went wrong… (error ID …)"`. The full
  exception is logged server-side under that ID; internal messages (Azure,
  database, file paths) are never sent to the client.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MAX_QUESTION_CHARS` | `2000` | Longest accepted chat question |
| `MAX_UPLOAD_MB` | `50` | Largest accepted PDF |
| `AZURE_LANGUAGE_ENDPOINT`, `AZURE_LANGUAGE_KEY` | set by the deploy workflow | PII detection service; unset turns the PII guardrail off |
| `PII_GUARDRAIL_ENABLED` | `true` | Switch the PII guardrail off without removing the keys |
| `PII_IGNORE_CATEGORIES` | `Person,Organization,Date,Age,URL` | Detected categories that are left in the question |
| `PII_MIN_CONFIDENCE` | `0.5` | Lowest confidence that is redacted |
| `PII_FAIL_MODE` | `open` | `open`: answer unredacted if the service fails; `closed`: return 503 |

## Next steps (not yet implemented)

| Guardrail | Why it is separate |
|---|---|
| Authentication and roles (Microsoft Entra ID; upload restricted to an admin role) | Needs an Entra app registration in the Azure tenant |
| Grounding check on chat answers | Belongs with the evals work (same judge prompts); Foundry groundedness is preview |
| Verify the policy against the live deployment | Runs on the first manual deploy; needs working Azure credentials in the workflow |
| KPI plausibility rules and human review of low-confidence extractions | Needs the golden KPI eval set to calibrate |
| Rate limiting per user | Needs authentication to identify users |
