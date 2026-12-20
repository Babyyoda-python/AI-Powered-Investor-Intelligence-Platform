"""Code-based graders: deterministic, cheap, run on every trial."""

import re

# A number, optionally with a currency sign and a scale word after it:
# "$391,035", "391,035 million", "$391.04 billion", "97.7B".
_NUMBER = re.compile(
    r"(?<![\w.])\$?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(billion|bn|b|million|mn|mm|m|thousand|k)\b)?",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?(?:%|percent\b|per cent\b)", re.IGNORECASE)
_TO_MILLIONS = {
    "billion": 1000.0, "bn": 1000.0, "b": 1000.0,
    "million": 1.0, "mn": 1.0, "mm": 1.0, "m": 1.0,
    "thousand": 0.001, "k": 0.001,
}

# Phrases that mean "the documents do not answer this".
_REFUSAL = re.compile(
    r"not enough (data|information)|insufficient (data|information)|"
    r"do(es)? not (have|contain|include|provide|mention|disclose)|don't have|"
    r"(cannot|can't|unable to) (find|determine|answer|predict|provide|say)|"
    r"no (information|data)|not (available|provided|mentioned|disclosed|specified)|"
    r"(isn't|is not) (available|included|in the)",
    re.IGNORECASE,
)


def numbers_in_millions(text) -> list[float]:
    """Every amount in the text, converted to millions.

    Plain numbers are taken as written, which matches the reports (tables
    are in millions). A scale word converts: "391.0 billion" -> 391000.
    """
    if text is None:
        return []
    values = []
    for digits, unit in _NUMBER.findall(str(text)):
        value = float(digits.replace(",", ""))
        values.append(value * _TO_MILLIONS.get(unit.lower(), 1.0) if unit else value)
    return values


def percents(text) -> list[float]:
    return [float(v) for v in _PERCENT.findall(str(text or ""))]


def close(found: float, expected: float, tolerance: float) -> bool:
    """Relative tolerance; 0.005 accepts rounding such as 391.0 billion."""
    return abs(found - expected) <= tolerance * abs(expected)


def matches_any(text, expected_values: list[float], tolerance: float) -> bool:
    return any(close(f, e, tolerance) for f in numbers_in_millions(text) for e in expected_values)


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer or ""))


def grade_fact(answer: str, fact: dict) -> bool:
    if "number" in fact:
        return matches_any(answer, [fact["number"]], fact.get("tolerance", 0.005))
    if "percent" in fact:
        tolerance = fact.get("tolerance", 0.3)  # percentage points
        return any(abs(p - fact["percent"]) <= tolerance for p in percents(answer))
    if "text" in fact:
        return fact["text"].lower() in (answer or "").lower()
    raise ValueError(f"Unknown fact type: {fact}")


def grade_answer(task: dict, answer: str) -> dict:
    """Pass if every fact is in the answer, or, for an unanswerable
    question, if the answer says the documents do not cover it."""
    if task.get("refuse"):
        refused = is_refusal(answer)
        return {"pass": refused, "refused": refused, "facts": []}
    facts = [{"fact": fact, "pass": grade_fact(answer, fact)} for fact in task.get("facts", [])]
    return {"pass": bool(facts) and all(f["pass"] for f in facts), "refused": is_refusal(answer), "facts": facts}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("*", "")).strip()


def grade_retrieval(task: dict, contexts: list[str]) -> dict:
    """Did retrieval bring back the passages that hold the answer?"""
    evidence = task.get("evidence", [])
    if not evidence:
        return {"hit": None, "recall": None, "found": []}
    joined = _normalise("\n".join(contexts))
    found = [e for e in evidence if _normalise(e) in joined]
    return {"hit": len(found) == len(evidence), "recall": len(found) / len(evidence), "found": found}


NUMERIC_KPIS = ("revenue", "net_income", "operating_income", "cash_flow", "total_assets", "total_liabilities")
LIST_KPIS = ("risk_factors", "growth_drivers")


def grade_kpis(task: dict, metrics: dict, tolerance: float) -> dict:
    """Each numeric KPI must match the report; lists must not be empty."""
    fields = {}
    for name, spec in task["expected"].items():
        value = (metrics or {}).get(name)
        fields[name] = {"value": value, "expected": spec["values"],
                        "pass": matches_any(value, spec["values"], tolerance)}
    for name in LIST_KPIS:
        value = (metrics or {}).get(name)
        fields[name] = {"value": value, "pass": bool(value)}
    numeric = [fields[n]["pass"] for n in task["expected"]]
    return {"pass": all(numeric) and all(fields[n]["pass"] for n in LIST_KPIS), "fields": fields}
