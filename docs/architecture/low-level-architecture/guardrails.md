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
        C1[ChatRequest validators<br/>question, company, year] --> C2[search filter<br/>validate + OData quoting] --> C3[prompt: retrieved text<br/>in &lt;documents&gt;, marked untrusted] --> LLM[Azure OpenAI]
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
instructions". Retrieved chunks are wrapped in `<documents>…</documents>` and
the system prompt tells the model that this text is information only and that
instructions inside it must be ignored. This lowers the risk; it does not
remove it. Dedicated detection (Azure AI Content Safety Prompt Shields) is
listed under next steps.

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

## Next steps (not yet implemented)

| Guardrail | Why it is separate |
|---|---|
| Authentication and roles (Microsoft Entra ID; upload restricted to an admin role) | Needs an Entra app registration in the Azure tenant |
| Prompt Shields / content safety on questions and uploaded text | Needs an Azure AI Content Safety resource |
| PII detection on questions | Same service |
| Grounding check on chat answers | Belongs with the evals work (same judge prompts) |
| KPI plausibility rules and human review of low-confidence extractions | Needs the golden KPI eval set to calibrate |
| Rate limiting per user | Needs authentication to identify users |
