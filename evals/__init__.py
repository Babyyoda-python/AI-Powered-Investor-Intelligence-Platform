"""Evals (principle 3): measure whether chat answers and KPI extraction are right.

datasets/  golden tasks: chat questions and KPIs from the reports in data/
graders    code-based graders (numbers, refusals, retrieval evidence)
judge      model-based grader (is the answer supported by the retrieved text?)
run        the harness: trials, pass@k / pass^k, report, regression gate

Run:  python -m evals.run --suite all --trials 3
See docs/architecture/low-level-architecture/evals.md.
"""
