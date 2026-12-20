"""Output guardrails: the model proposes, the application decides.

Extracted KPIs are normalised and bounded before they are saved or shown,
whatever the model returned.
"""

MAX_VALUE_CHARS = 100
MAX_LIST_ITEMS = 10
MAX_ITEM_CHARS = 500

SCALAR_FIELDS = (
    "revenue",
    "net_income",
    "operating_income",
    "cash_flow",
    "total_assets",
    "total_liabilities",
)
LIST_FIELDS = ("risk_factors", "growth_drivers")


def _scalar(value) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    if not text or text.lower() in ("null", "none", "n/a"):
        return None
    return text[:MAX_VALUE_CHARS]


def _items(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        # A single string: one item per line or bullet, never per character.
        value = [part.lstrip("-•* ").strip() for part in value.splitlines()]
    items = []
    for item in value:
        text = " ".join(str(item).split())
        if text:
            items.append(text[:MAX_ITEM_CHARS])
        if len(items) == MAX_LIST_ITEMS:
            break
    return items


def sanitize_metrics(metrics: dict) -> dict:
    """Return KPIs with bounded scalar strings and lists of strings."""
    clean = {field: _scalar(metrics.get(field)) for field in SCALAR_FIELDS}
    clean.update({field: _items(metrics.get(field)) for field in LIST_FIELDS})
    return clean
