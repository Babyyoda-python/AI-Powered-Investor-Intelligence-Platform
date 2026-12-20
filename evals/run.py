"""Eval harness: run the golden tasks against the real pipeline.

    python -m evals.run --suite all --trials 3

Needs the Azure settings the app uses (.env or environment) and the three
reports in data/raw_pdfs ingested into the search index.

* chat: each question runs through the same retrieval and answer code as
  /api/chat (routes.chat.retrieve_contexts / generate_answer). The semantic
  cache is not used, so every trial really calls the model.
* kpi: KPI extraction for each report, compared with the golden figures.

Trials: each task runs k times. pass@k = passed at least once;
pass^k = passed every time. The regression gate uses the mean pass rate
over all regression trials (chat regression tasks + KPI tasks).

Writes evals/results/<timestamp>/report.json and report.md, prints the
summary, and exits 1 if the regression pass rate is below --threshold.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DATASETS = Path(__file__).parent / "datasets"
REQUIRED_SETTINGS = (
    "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION",
    "AZURE_OPENAI_CHAT_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    "AZURE_SEARCH_ENDPOINT", "AZURE_SEARCH_API_KEY", "AZURE_SEARCH_INDEX_NAME",
)
RESULTS = Path(__file__).parent / "results"


def load_chat_tasks() -> list[dict]:
    with open(DATASETS / "chat.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_kpi_golden() -> dict:
    return json.loads((DATASETS / "kpi_golden.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ targets
# Imported lazily so that CACHE_ENABLED can be set before the app loads.

def chat_target(task: dict) -> dict:
    from routes.chat import generate_answer, retrieve_contexts
    contexts = retrieve_contexts(task["question"], task.get("company"), task.get("year"))
    answer = generate_answer(task["question"], contexts)
    return {"contexts": contexts, "answer": answer}


def kpi_target(task: dict) -> dict:
    from llm.embeddings import get_embeddings
    from rag.kpi_extractor_rag import extract_financial_metrics
    from vectorstore.azure_ai_search import AzureAISearchVectorStore, Retriever
    store = AzureAISearchVectorStore(
        endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        api_key=os.getenv("AZURE_SEARCH_API_KEY"),
        index_name=os.getenv("AZURE_SEARCH_INDEX_NAME"),
    )
    retriever = Retriever(store.client, embeddings=get_embeddings())
    extract = getattr(extract_financial_metrics, "__wrapped__", extract_financial_metrics)
    return {"metrics": extract(retriever=retriever, company=task["company"], year=task["year"])}


def default_judge(question, contexts, answer):
    from evals.judge import judge_groundedness
    return judge_groundedness(question, contexts, answer)


# ------------------------------------------------------------------ suites

def _timed(fn, *args):
    start = time.perf_counter()
    try:
        return fn(*args), None, time.perf_counter() - start
    except Exception as exc:  # a failed trial is a result, not a crash
        return None, f"{type(exc).__name__}: {exc}"[:300], time.perf_counter() - start


def run_chat(tasks, trials, target=None, judge=None) -> list[dict]:
    from evals.graders import grade_answer, grade_retrieval
    target = target or chat_target
    results = []
    for task in tasks:
        runs = []
        for _ in range(trials):
            output, error, seconds = _timed(target, task)
            run = {"seconds": round(seconds, 2), "error": error}
            if output is None:
                run.update({"pass": False})
            else:
                grade = grade_answer(task, output["answer"])
                run.update({
                    "pass": grade["pass"],
                    "answer": output["answer"],
                    "grade": grade,
                    "retrieval": grade_retrieval(task, output["contexts"]),
                })
                if judge is not None:
                    verdict, judge_error, _ = _timed(judge, task["question"], output["contexts"], output["answer"])
                    run["grounded"] = verdict.get("supported") if verdict else None
                    run["judge"] = verdict or {"error": judge_error}
            runs.append(run)
        results.append(_summarise_task(task, runs))
    return results


def run_kpi(golden, trials, target=None) -> list[dict]:
    from evals.graders import grade_kpis
    target = target or kpi_target
    results = []
    for task in golden["tasks"]:
        runs = []
        for _ in range(trials):
            output, error, seconds = _timed(target, task)
            run = {"seconds": round(seconds, 2), "error": error}
            if output is None:
                run["pass"] = False
            else:
                run.update(grade_kpis(task, output["metrics"], golden.get("tolerance", 0.005)))
            runs.append(run)
        results.append(_summarise_task({**task, "suite": "regression"}, runs))
    return results


def _summarise_task(task, runs) -> dict:
    passes = [r["pass"] for r in runs]
    return {
        "id": task["id"],
        "suite": task.get("suite", "regression"),
        "pass_at_k": any(passes),
        "pass_all_k": all(passes),
        "pass_rate": sum(passes) / len(passes),
        "trials": runs,
    }


# ------------------------------------------------------------------ report

def _rate(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def summarise(chat_results, kpi_results) -> dict:
    summary = {}
    for suite in ("regression", "capability"):
        tasks = [t for t in chat_results if t["suite"] == suite]
        if not tasks:
            continue
        trials = [r for t in tasks for r in t["trials"]]
        seconds = sorted(r["seconds"] for r in trials)
        summary[f"chat_{suite}"] = {
            "tasks": len(tasks),
            "pass_at_k": _rate(t["pass_at_k"] for t in tasks),
            "pass_all_k": _rate(t["pass_all_k"] for t in tasks),
            "trial_pass_rate": _rate(r["pass"] for r in trials),
            "retrieval_hit_rate": _rate(r.get("retrieval", {}).get("hit") for r in trials),
            "evidence_recall": _rate(r.get("retrieval", {}).get("recall") for r in trials),
            "grounded_rate": _rate(r.get("grounded") for r in trials),
            "errors": sum(1 for r in trials if r["error"]),
            "latency_p50_s": statistics.median(seconds) if seconds else None,
            "latency_max_s": seconds[-1] if seconds else None,
        }
    if kpi_results:
        trials = [r for t in kpi_results for r in t["trials"]]
        fields = {}
        for trial in trials:
            for name, field in trial.get("fields", {}).items():
                fields.setdefault(name, []).append(field["pass"])
        summary["kpi"] = {
            "tasks": len(kpi_results),
            "pass_at_k": _rate(t["pass_at_k"] for t in kpi_results),
            "pass_all_k": _rate(t["pass_all_k"] for t in kpi_results),
            "trial_pass_rate": _rate(r["pass"] for r in trials),
            "field_accuracy": {name: _rate(v) for name, v in fields.items()},
            "errors": sum(1 for r in trials if r["error"]),
        }
    regression = [r["pass"] for t in chat_results + kpi_results if t["suite"] == "regression" for r in t["trials"]]
    summary["regression_pass_rate"] = _rate(regression)
    return summary


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run_config(args) -> dict:
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_sha(),
        "trials": args.trials,
        "chat_deployment": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
        "judge_deployment": (os.getenv("EVAL_JUDGE_DEPLOYMENT") or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")) if args.judge else None,
        "search_mode": os.getenv("SEARCH_MODE", "hybrid"),
        "semantic_config": os.getenv("SEARCH_SEMANTIC_CONFIG", ""),
        "chat_top_k": os.getenv("CHAT_TOP_K", "10"),
        "cache_enabled": os.getenv("CACHE_ENABLED"),
    }


def _fmt(value) -> str:
    """Rates (0-1) as percentages."""
    if value is None:
        return "–"
    if isinstance(value, float) and value <= 1:
        return f"{value:.0%}"
    return str(value)


def _secs(value) -> str:
    return "–" if value is None else f"{value:.1f}"


def markdown(report: dict) -> str:
    s, c = report["summary"], report["config"]
    lines = [
        f"# Eval report {c['time']}",
        "",
        f"Commit `{c['git']}` · chat `{c['chat_deployment']}` · judge `{c['judge_deployment']}` · "
        f"search `{c['search_mode']}` · top-k {c['chat_top_k']} · {c['trials']} trial(s)",
        "",
        f"**Regression pass rate: {_fmt(s.get('regression_pass_rate'))}** "
        f"(gate {report['threshold']:.0%}: {'PASS' if report['gate_passed'] else 'FAIL'})",
        "",
    ]
    chat_rows = [(k, v) for k, v in s.items() if k.startswith("chat_")]
    if chat_rows:
        lines += ["| Suite | Tasks | pass@k | pass^k | Trial pass | Retrieval hit | Evidence recall | Grounded | Errors | p50 s |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, v in chat_rows:
            lines.append(f"| {name} | {v['tasks']} | {_fmt(v['pass_at_k'])} | {_fmt(v['pass_all_k'])} | "
                         f"{_fmt(v['trial_pass_rate'])} | {_fmt(v['retrieval_hit_rate'])} | {_fmt(v['evidence_recall'])} | "
                         f"{_fmt(v['grounded_rate'])} | {v['errors']} | {_secs(v['latency_p50_s'])} |")
        lines.append("")
    if "kpi" in s:
        k = s["kpi"]
        lines += [f"**KPI extraction:** {k['tasks']} reports · pass@k {_fmt(k['pass_at_k'])} · "
                  f"pass^k {_fmt(k['pass_all_k'])} · errors {k['errors']}", "",
                  "| KPI | Accuracy |", "|---|---|"]
        lines += [f"| {name} | {_fmt(acc)} |" for name, acc in k["field_accuracy"].items()]
        lines.append("")
    failed = [t for t in report["tasks"] if not t["pass_all_k"]]
    if failed:
        lines += ["## Tasks that failed at least one trial", ""]
        for task in failed:
            trial = next(r for r in task["trials"] if not r["pass"])
            detail = trial.get("error") or (trial.get("answer") or "")[:200].replace("\n", " ")
            if "fields" in trial:
                detail = ", ".join(f"{n}={f['value']!r}" for n, f in trial["fields"].items() if not f["pass"])
            lines.append(f"- `{task['id']}` ({task['suite']}, pass rate {_fmt(task['pass_rate'])}): {detail}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the evals.")
    parser.add_argument("--suite", choices=("chat", "kpi", "all"), default="all")
    parser.add_argument("--trials", type=int, default=1, help="runs per task (k)")
    parser.add_argument("--only", default="", help="run only tasks whose id contains this text")
    parser.add_argument("--no-judge", dest="judge", action="store_false", help="skip the LLM groundedness judge")
    parser.add_argument("--threshold", type=float, default=0.9, help="minimum regression pass rate")
    parser.add_argument("--use-cache", action="store_true", help="keep the Redis caches on (default off)")
    parser.add_argument("--out", default=str(RESULTS))
    parser.add_argument("--allow-missing-settings", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv()
    if not args.use_cache:
        os.environ["CACHE_ENABLED"] = "false"
    missing = [name for name in REQUIRED_SETTINGS if not os.getenv(name)]
    if missing and not args.allow_missing_settings:
        print("Missing settings (set them in .env or the environment): " + ", ".join(missing), file=sys.stderr)
        return 2

    chat_tasks = [t for t in load_chat_tasks() if args.only in t["id"]]
    golden = load_kpi_golden()
    golden["tasks"] = [t for t in golden["tasks"] if args.only in t["id"]]

    chat_results = run_chat(chat_tasks, args.trials, judge=default_judge if args.judge else None) if args.suite in ("chat", "all") else []
    kpi_results = run_kpi(golden, args.trials) if args.suite in ("kpi", "all") else []

    summary = summarise(chat_results, kpi_results)
    rate = summary.get("regression_pass_rate")
    report = {
        "config": run_config(args),
        "threshold": args.threshold,
        "gate_passed": rate is not None and rate >= args.threshold,
        "summary": summary,
        "tasks": chat_results + kpi_results,
    }

    out = Path(args.out) / report["config"]["time"].replace(":", "")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    text = markdown(report)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Report: {out}")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(text)
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
