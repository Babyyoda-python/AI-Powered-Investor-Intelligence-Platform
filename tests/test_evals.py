"""Evals harness: graders, golden data and the runner (no Azure calls)."""

import json
import re
from pathlib import Path

import pytest

import evals.run as run
from evals.graders import (
    grade_answer,
    grade_kpis,
    grade_retrieval,
    is_refusal,
    numbers_in_millions,
)

MARKDOWN = {c: Path(f"data/markdown/2024_{c}.md").read_text(encoding="utf-8") for c in ("Apple", "Microsoft", "Tesla")}


# ---------------------------------------------------------------- golden data

def test_every_golden_kpi_is_printed_in_its_report():
    golden = run.load_kpi_golden()
    for task in golden["tasks"]:
        text = MARKDOWN[task["company"]].replace("*", "")
        for name, spec in task["expected"].items():
            for value in spec["values"]:
                assert f"{value:,}" in text, (task["id"], name, value)


def test_chat_evidence_is_in_the_reports():
    for task in run.load_chat_tasks():
        reports = [MARKDOWN[task["company"]]] if task.get("company") else list(MARKDOWN.values())
        for evidence in task.get("evidence", []):
            assert any(evidence in r.replace("*", "") for r in reports), (task["id"], evidence)


def test_chat_tasks_are_well_formed():
    tasks = run.load_chat_tasks()
    assert len({t["id"] for t in tasks}) == len(tasks)
    for task in tasks:
        assert task["suite"] in ("regression", "capability")
        assert task.get("refuse") or task.get("facts"), task["id"]
    assert any(t.get("refuse") for t in tasks)


# ---------------------------------------------------------------- graders

@pytest.mark.parametrize("text, expected", [
    ("Total net sales were $391,035 million.", 391035),
    ("Revenue was $391.04 billion", 391040),
    ("about 391 billion", 391000),
    ("$97.7B in revenue", 97700),
    ("**245,122**", 245122),
])
def test_numbers_are_read_in_millions(text, expected):
    assert any(abs(v - expected) < 0.5 for v in numbers_in_millions(text))


def test_facts_pass_with_rounding_and_fail_on_wrong_numbers():
    task = {"facts": [{"number": 391035}]}
    assert grade_answer(task, "Apple's total net sales were $391.0 billion.")["pass"]
    assert grade_answer(task, "Apple's total net sales were $391,035 million.")["pass"]
    assert not grade_answer(task, "Apple's total net sales were $383,285 million.")["pass"]


def test_percent_and_text_facts():
    margin = {"facts": [{"percent": 31.5, "tolerance": 0.3}]}
    assert grade_answer(margin, "The operating margin was about 31.5%.")["pass"]
    assert not grade_answer(margin, "The operating margin was 29%.")["pass"]
    both = {"facts": [{"text": "Apple"}, {"number": 145913, "tolerance": 0.01}]}
    assert grade_answer(both, "Apple, by about $145.9 billion.")["pass"]
    assert not grade_answer(both, "Microsoft, by about $145.9 billion.")["pass"]


def test_refusals():
    task = {"refuse": True}
    assert grade_answer(task, "I'm sorry, the reports do not contain a 2030 forecast.")["pass"]
    assert grade_answer(task, "I do not have enough data to answer that.")["pass"]
    assert not grade_answer(task, "Apple's revenue in 2030 will be $500 billion.")["pass"]
    assert is_refusal("That information is not available in the documents.")


def test_retrieval_evidence_ignores_markdown_bold():
    task = {"evidence": ["118,548", "245,122"]}
    full = grade_retrieval(task, ["|Net cash from operations|**118,548**|", "revenue 245,122"])
    assert full == {"hit": True, "recall": 1.0, "found": ["118,548", "245,122"]}
    half = grade_retrieval(task, ["revenue 245,122"])
    assert half["hit"] is False and half["recall"] == 0.5
    assert grade_retrieval({}, ["x"])["hit"] is None


def test_kpi_grading_accepts_alternatives_and_needs_lists():
    golden = run.load_kpi_golden()
    tesla = next(t for t in golden["tasks"] if t["company"] == "Tesla")
    metrics = {
        "revenue": "$97,690 million", "net_income": "7,130", "operating_income": "7,076",
        "cash_flow": "$14.9 billion", "total_assets": "122,070", "total_liabilities": "48,390",
        "risk_factors": ["Competition"], "growth_drivers": ["Energy storage"],
    }
    assert grade_kpis(tesla, metrics, 0.005)["pass"]
    assert not grade_kpis(tesla, {**metrics, "revenue": "81,462"}, 0.005)["pass"]
    assert not grade_kpis(tesla, {**metrics, "risk_factors": []}, 0.005)["pass"]
    assert not grade_kpis(tesla, None, 0.005)["pass"]


# ---------------------------------------------------------------- runner

def _perfect_chat(task):
    """A pipeline that answers every golden question correctly."""
    if task.get("refuse"):
        return {"contexts": [], "answer": "The reports do not contain that information."}
    parts = []
    for fact in task["facts"]:
        if "number" in fact:
            parts.append(f"{fact['number']:,}")
        elif "percent" in fact:
            parts.append(f"{fact['percent']}%")
        else:
            parts.append(fact["text"])
    return {"contexts": list(task.get("evidence", [])), "answer": "Answer: " + ", ".join(parts)}


def _perfect_kpi(task):
    metrics = {n: f"{s['values'][0]:,}" for n, s in task["expected"].items()}
    return {"metrics": {**metrics, "risk_factors": ["r"], "growth_drivers": ["g"]}}


def test_perfect_pipeline_scores_100_percent():
    chat = run.run_chat(run.load_chat_tasks(), trials=2, target=_perfect_chat,
                        judge=lambda q, c, a: {"supported": True})
    kpi = run.run_kpi(run.load_kpi_golden(), trials=2, target=_perfect_kpi)
    summary = run.summarise(chat, kpi)
    assert summary["regression_pass_rate"] == 1.0
    assert summary["chat_regression"]["retrieval_hit_rate"] == 1.0
    assert summary["chat_capability"]["pass_all_k"] == 1.0
    assert summary["kpi"]["field_accuracy"]["revenue"] == 1.0


def test_pass_at_k_and_pass_all_k_differ_for_flaky_tasks():
    calls = iter([True, False, True])

    def flaky(task):
        return {"contexts": [], "answer": "391,035" if next(calls) else "unknown"}

    (result,) = run.run_chat([{"id": "t", "suite": "regression", "question": "q", "facts": [{"number": 391035}]}],
                             trials=3, target=flaky, judge=None)
    assert result["pass_at_k"] is True and result["pass_all_k"] is False
    assert result["pass_rate"] == pytest.approx(2 / 3)


def test_errors_are_failed_trials_not_crashes():
    def broken(task):
        raise RuntimeError("search down")

    (result,) = run.run_chat([{"id": "t", "question": "q", "facts": [{"number": 1}]}], 1, target=broken)
    assert result["pass_rate"] == 0 and "search down" in result["trials"][0]["error"]


def test_main_writes_report_and_gates(tmp_path, monkeypatch):
    # main() turns the caches off via the environment; restore it afterwards.
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(run, "chat_target", _perfect_chat)
    monkeypatch.setattr(run, "kpi_target", _perfect_kpi)
    for name in run.REQUIRED_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    assert run.main(["--suite", "all", "--no-judge", "--out", str(tmp_path)]) == 2  # nothing configured
    for name in run.REQUIRED_SETTINGS:
        monkeypatch.setenv(name, "test")
    assert run.main(["--suite", "all", "--no-judge", "--out", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    report = json.loads((folder / "report.json").read_text())
    assert report["gate_passed"] and report["summary"]["regression_pass_rate"] == 1.0
    assert "Regression pass rate: 100%" in (folder / "report.md").read_text()
    assert "| chat_regression | 10 |" in (folder / "report.md").read_text()

    monkeypatch.setattr(run, "chat_target", lambda task: {"contexts": [], "answer": "no idea"})
    assert run.main(["--suite", "chat", "--no-judge", "--out", str(tmp_path / "bad")]) == 1
    text = next((tmp_path / "bad").iterdir()).joinpath("report.md").read_text()
    assert "FAIL" in text and re.search(r"`apple-revenue` \(regression", text)
