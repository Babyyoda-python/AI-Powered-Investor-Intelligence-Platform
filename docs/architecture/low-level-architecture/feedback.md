# User feedback loop (principle 6): low-level design

Goal: learn from real users. Every chat answer can be rated; a bad rating is
tied to the trace that produced the answer, takes the answer out of the
cache, and can become an eval case so the same failure can't come back.

Code: [`feedback/`](../../../feedback/), [`routes/feedback.py`](../../../routes/feedback.py),
[`evals/feedback_export.py`](../../../evals/feedback_export.py) · Tests:
[`tests/test_feedback.py`](../../../tests/test_feedback.py)

## The loop

```mermaid
flowchart LR
    C["POST /api/chat<br/>answer + answer_id"] --> R[("Redis<br/>answer record, 24 h")]
    U["👍 / 👎<br/>reason + comment"] --> F["POST /api/feedback"]
    R --> F
    F --> PG[("PostgreSQL<br/>chat_feedback")]
    F -->|"👎"| EV["Evict semantic-cache entry"]
    F --> AI["Application Insights<br/>answer_trace_id"]
    PG --> X["evals.feedback_export<br/>draft eval tasks + triage hint"]
    X --> REV["Reviewer confirms,<br/>adds expected facts"]
    REV --> DS["evals/datasets/chat.jsonl<br/>regression suite"]
```

1. **Answer.** `/api/chat` returns an `answer_id` with every answer (fresh or
   from the semantic cache). Behind it, Redis keeps a record of what produced
   the answer: question (already PII-redacted), answer, company, year,
   retrieved chunks (up to 20,000 characters), whether it came from the
   cache and its cache key, trace ID, and prompt, data and app versions.
   The record expires after `FEEDBACK_WINDOW_HOURS` (default 24), so only
   rated answers are kept for good. Without Redis there is no `answer_id` and
   the dashboard shows no rating buttons.
2. **Rate.** The dashboard shows 👍 / 👎 under each answer. 👎 offers a reason
   (`incorrect`, `incomplete`, `irrelevant`, `other`) and an optional comment
   such as the correct figure.
3. **Store.** `POST /api/feedback` validates the request, loads the record
   (`410` once it has expired) and writes one row per answer to
   `chat_feedback`; rating again replaces the earlier rating. Comments go
   through the same PII guardrail as questions, and are capped at 1,000
   characters.
4. **Act.**
   * 👎 deletes the answer's semantic-cache entry, so the next user asking
     the same question gets a fresh answer, not the bad one.
   * The request span gets `invint.feedback.rating`, `reason`,
     `cache_evicted` and `answer_trace_id` (the trace of the rated answer).
   * `feedback.up` / `feedback.down` are counted with the other events
     (`/api/cache/stats`, and the `invint.events` metric).
5. **Learn.** `python -m evals.feedback_export --days 30` writes the 👎
   answers as draft tasks to `evals/datasets/candidates/` (not loaded by the
   eval runner). A reviewer checks each one, adds the expected facts (or
   `refuse: true`) and moves it into `chat.jsonl`.

## Feedback is not ground truth

A 👎 can mean a wrong answer, wrong retrieval, missing data, a question the
reports can't answer, or just a user who wanted something else. So a 👎 never
changes data or prompts by itself; it starts an investigation. The export
suggests where to start, using the eval graders:

| Suggested triage | When | Look at |
|---|---|---|
| `from_cache` | The answer came from the semantic cache (now evicted) | Was the cached question really the same? Consider a stricter `SEMANTIC_CACHE_THRESHOLD` |
| `retrieval_or_missing_data` | The answer says the reports don't cover it | Retrieved chunks; is the report ingested? |
| `not_grounded` | Figures in the answer are not in the retrieved chunks | Prompt / model: a hallucinated or computed number |
| `check_answer` | Grounded in the chunks | Wrong chunk chosen, wrong year, or not a real problem |

The `triage` column in `chat_feedback` is there for the reviewer's verdict
(`wrong_answer`, `wrong_retrieval`, `missing_data`, `ux`, `not_a_problem`).

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/feedback` | `{answer_id, rating: "up"\|"down", reason?, comment?}` → `201 {feedback_id, cache_evicted}`; `400` invalid; `410` expired |
| `GET /api/feedback/summary?days=30` | 👍 / 👎 counts, satisfaction, 👎 reasons, and counts per prompt version (to compare prompts) |
| `GET /api/feedback/reasons` | The reason codes and their labels |

## Storage

`chat_feedback` (PostgreSQL, created by `database/create_table.py`): one row
per rated answer, unique on `answer_id`. It holds the rating, reason,
comment, question, answer, company, year, retrieved chunks (JSON), whether it
was a cache hit, trace ID, prompt / data / app versions, created and updated
times, and the reviewer's triage. It is written with SQLAlchemy Core, so the
tests run the same code on SQLite.

## Queries (Application Insights → Logs)

```kusto
// Every 👎 with the full trace of the answer that was rated
let downs = requests
  | where name has "/api/feedback" and customDimensions["invint.feedback.rating"] == "down"
  | project rated_at = timestamp, reason = tostring(customDimensions["invint.feedback.reason"]),
            op = tostring(customDimensions["invint.feedback.answer_trace_id"]);
downs
| join kind=inner (union requests, dependencies) on $left.op == $right.operation_Id
| project rated_at, reason, timestamp, itemType, name, duration, success, customDimensions
| order by rated_at desc, timestamp asc

// Satisfaction per day
requests
| where name has "/api/feedback"
| extend rating = tostring(customDimensions["invint.feedback.rating"])
| summarize up = countif(rating == "up"), down = countif(rating == "down") by bin(timestamp, 1d)
| extend satisfaction = round(todouble(up) / (up + down), 3)
```

## Not done yet

* **KPI corrections:** rating and correcting the extracted KPIs on the
  dashboard (feeds `evals/datasets/kpi_golden.json`).
* **Implicit signals:** a rephrased retry of the same question, or an
  abandoned chat, as a weak 👎.
* **Who rated:** there is no authentication yet, so ratings are anonymous;
  rate limiting arrives with authentication (guardrails).
