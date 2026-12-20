"""Turn thumbs-down answers into draft eval tasks (principle 6 → principle 3).

    python -m evals.feedback_export --days 30

Writes evals/datasets/candidates/feedback-<date>.jsonl: one draft task per
thumbs-down answer, in the chat.jsonl format, with the evidence a reviewer
needs (the answer, the user's reason and comment, the retrieved chunks, the
trace ID and versions) and a suggested triage:

  retrieval_or_missing_data  the answer said the reports don't cover it
  not_grounded               figures in the answer are not in the retrieved chunks
  check_answer               grounded, so check the question/answer itself
  from_cache                 served from the semantic cache (now evicted)

Feedback is not ground truth. A reviewer confirms each case, fills in the
expected `facts` (or `refuse`), and moves it into chat.jsonl, where it then
guards against the same failure coming back.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from evals.graders import is_refusal, numbers_in_millions

OUT_DIR = Path(__file__).parent / "datasets" / "candidates"


def suggest_triage(row: dict) -> str:
    if row.get("semantic_hit"):
        return "from_cache"
    answer = row.get("answer") or ""
    if is_refusal(answer):
        return "retrieval_or_missing_data"
    context_numbers = set()
    for chunk in row.get("contexts") or []:
        context_numbers.update(round(n, 1) for n in numbers_in_millions(chunk))
    answer_numbers = {round(n, 1) for n in numbers_in_millions(answer) if n >= 10}  # skip years-as-counts noise
    answer_numbers = {n for n in answer_numbers if not 1990 <= n <= 2100}
    if answer_numbers and not answer_numbers <= context_numbers:
        return "not_grounded"
    return "check_answer"


def to_candidate(row: dict) -> dict:
    return {
        "id": f"feedback-{row['id']}",
        "suite": "regression",
        "question": row["question"],
        "company": row.get("company"),
        "year": row.get("year"),
        "facts": [],
        "review": {
            "todo": "Confirm the failure, then add facts (or set refuse: true) and move to chat.jsonl",
            "suggested_triage": suggest_triage(row),
            "bad_answer": row["answer"],
            "reason": row.get("reason"),
            "comment": row.get("comment"),
            "trace_id": row.get("trace_id"),
            "prompt_version": row.get("prompt_version"),
            "data_version": row.get("data_version"),
            "app_version": row.get("app_version"),
            "rated_at": str(row.get("updated_at")),
            "retrieved_chunks": len(row.get("contexts") or []),
        },
    }


def export(engine, days: int, out_dir: Path = OUT_DIR) -> Path | None:
    from feedback.store import thumbs_down
    rows = thumbs_down(engine, days)
    if not rows:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"feedback-{datetime.now(timezone.utc):%Y%m%d}.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(to_candidate(row), default=str) + "\n")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export thumbs-down feedback as draft eval tasks.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv()
    from database.postgres_sql import get_engine

    path = export(get_engine(), args.days, Path(args.out))
    print(f"Wrote {path}" if path else "No thumbs-down feedback in that period.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
