# Evals (principle 3): low-level design

Goal: know whether chat answers and KPI extraction are right, and see when a
change makes them better or worse.

Code: [`evals/`](../../../evals/) · Tests:
[`tests/test_evals.py`](../../../tests/test_evals.py) · Workflow:
[`.github/workflows/evals.yaml`](../../../.github/workflows/evals.yaml)

## How a run works

```mermaid
flowchart LR
    D[(Golden tasks<br/>chat.jsonl<br/>kpi_golden.json)] --> R[Runner<br/>k trials per task]
    R --> P[Real pipeline<br/>retrieve_contexts → generate_answer<br/>extract_financial_metrics<br/>caches off]
    P --> G1[Code graders<br/>numbers, %, refusals,<br/>retrieval evidence, KPIs]
    P --> G2[LLM judge<br/>grounded in the<br/>retrieved text?]
    G1 --> S["Summary<br/>pass@k, pass^k,<br/>per-KPI accuracy"]
    G2 --> S
    S --> O["report.md + report.json<br/>gate: regression ≥ 90%"]
```

The runner calls the same functions as `/api/chat` (`retrieve_contexts`,
`generate_answer`) and the same KPI extraction as ingestion. Only the HTTP
layer, the PII redaction and the semantic cache are skipped. The Redis
caches are turned off, so every trial really searches and calls the model.

## Golden data

All from the three 2024 reports in `data/` (Apple, Microsoft, Tesla). A test
(`test_every_golden_kpi_is_printed_in_its_report`) checks that every golden
figure appears in its report, so a typo in the dataset fails CI.

| Dataset | Tasks | What passes |
|---|---|---|
| `kpi_golden.json` | 3 reports × 6 numeric KPIs | Each KPI within 0.5% of the figure in the report (rounding such as "$391.0 billion" is fine); Tesla net income accepts 7,091 or 7,130; risk factors and growth drivers must not be empty |
| `chat.jsonl` regression (10) | 8 figure lookups + 2 unanswerable questions | The figure is in the answer; for unanswerable questions, the answer says the reports do not cover it |
| `chat.jsonl` capability (4) | Margin, growth and ratio arithmetic; a cross-company comparison with no company filter | The computed value is in the answer (percentage points tolerance) |

Each chat task also lists **evidence**: strings that must be in the
retrieved chunks for the answer to be possible. This separates "search
didn't find it" from "the model got it wrong".

**From user feedback** (principle 6): `python -m evals.feedback_export`
writes 👎 answers as draft tasks to `datasets/candidates/` (git-ignored,
not loaded by the runner), each with a suggested triage. A reviewer confirms
the failure, adds the expected facts and moves the task into `chat.jsonl`.
See [`feedback.md`](feedback.md).

## Graders

| Grader | Kind | Checks |
|---|---|---|
| `grade_answer` | Code | Numbers in any format (`391,035`, `$391.0 billion`, `97.7B`) converted to millions; percentages; required text; refusal phrases |
| `grade_retrieval` | Code | Retrieval hit (all evidence found) and evidence recall |
| `grade_kpis` | Code | Per-KPI numeric match; lists present |
| `judge_groundedness` | Model | Every claim in the answer is supported by the retrieved text. Structured output on the GA chat API; `EVAL_JUDGE_DEPLOYMENT` picks a different model so the answering model doesn't grade itself. Azure's groundedness detection is preview, so it is not used |

The judge's verdict is reported (grounded rate) but does not decide pass or
fail. Code graders decide, because they are deterministic. The judge should
be calibrated against a human review of a sample before it gates anything.

## Metrics

| Metric | Meaning |
|---|---|
| pass@k | Task passed in at least one of k trials |
| pass^k | Task passed in every trial: the reliability users see |
| Trial pass rate | Passed trials / all trials |
| Retrieval hit rate, evidence recall | Did search bring back the passages needed |
| Grounded rate | Share of answers the judge found fully supported |
| KPI field accuracy | Per KPI, across reports and trials |
| Errors, latency p50 | Failed calls (content filter, timeouts) and speed |

**Gate:** the regression pass rate (chat regression + KPI trials) must be
at least `--threshold` (default 90%), or the run exits with code 1. The
capability suite is reported but does not gate. It is where improvements
show up.

## Running

Locally, with the app's `.env` and the three reports ingested:

```bash
python -m evals.run --suite all --trials 3        # everything
python -m evals.run --suite chat --only apple     # a subset
python -m evals.run --no-judge                    # no judge calls
```

The report goes to `evals/results/<time>/` (`report.md`, `report.json`;
not committed). It records the commit, deployments, search mode and
top-k, so runs can be compared.

In GitHub: **Actions → Evals → Run workflow**. Manual only. It reads the
existing index and changes nothing in Azure, but it costs tokens. The
summary appears on the run page and the report is attached as an artifact.

Cost per run with `--trials 3`, roughly: 42 chat answers, 42 judge calls
and 9 KPI extractions (each with 5 searches).

## Next steps

| Step | Why it waits |
|---|---|
| First baseline run | Needs the Azure credentials in GitHub secrets to work (the deploy run failed at Azure Login) and the reports ingested |
| Tune retrieval (`CHAT_TOP_K`, `SEARCH_VECTOR_K`, semantic ranker) | Compare reports before and after each change |
| Run the regression suite on every PR | After the baseline is stable; it needs the secrets and costs tokens per PR |
| Human review of judge verdicts | Calibrates the judge before it is used as a gate |
| Add questions from user feedback | The export is built ([`feedback.md`](feedback.md)); it needs real users' ratings |
