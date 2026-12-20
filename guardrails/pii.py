"""PII guardrail: remove personal identifiers from chat questions.

Uses Azure AI Language PII detection (generally available; REST API
version 2024-11-01). The Azure AI Foundry PII content filter is preview
and is not used.

The question is redacted before it reaches the semantic cache, retrieval,
Azure OpenAI or any log, so identifiers a user pastes in (an email, a
phone number, a card or account number, an ID number, a connection
string) are not stored or sent on.

Names of people and companies, dates and ages are left alone: investor
questions are about "Apple" and "Tim Cook" in "2024". Reports are not
scanned: their names are public, and every chunk would count against the
free tier.

Detected values become labels such as "[Email]" so the model still reads a
sensible question.

Settings (environment):
  AZURE_LANGUAGE_ENDPOINT, AZURE_LANGUAGE_KEY  service; unset = guardrail off
  PII_GUARDRAIL_ENABLED     default true
  PII_IGNORE_CATEGORIES     comma list, default Person,Organization,Date,Age,URL
  PII_MIN_CONFIDENCE        default 0.5
  PII_FAIL_MODE             "open" (default): if the service fails, use the
                            question as typed and log a warning;
                            "closed": reject the question with a 503
"""

import logging
import os
from dataclasses import dataclass, field

import httpx

from cache import redis_client
from guardrails.inputs import InputRejected
from observability.tracing import span

logger = logging.getLogger("invint.guardrails")

API_VERSION = "2024-11-01"
DEFAULT_IGNORED = "Person,Organization,Date,Age,URL"
TIMEOUT_SECONDS = 5.0


@dataclass
class PiiResult:
    text: str
    categories: list[str] = field(default_factory=list)


def _settings() -> dict:
    return {
        "enabled": os.getenv("PII_GUARDRAIL_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"),
        "endpoint": os.getenv("AZURE_LANGUAGE_ENDPOINT", "").strip().rstrip("/"),
        "key": os.getenv("AZURE_LANGUAGE_KEY", "").strip(),
        "ignored": {
            c.strip().lower()
            for c in os.getenv("PII_IGNORE_CATEGORIES", DEFAULT_IGNORED).split(",")
            if c.strip()
        },
        "min_confidence": float(os.getenv("PII_MIN_CONFIDENCE", "0.5")),
        "fail_closed": os.getenv("PII_FAIL_MODE", "open").strip().lower() == "closed",
    }


def is_configured() -> bool:
    s = _settings()
    return bool(s["enabled"] and s["endpoint"] and s["key"])


def _detect(text: str, endpoint: str, key: str) -> list[dict]:
    response = httpx.post(
        f"{endpoint}/language/:analyze-text",
        params={"api-version": API_VERSION},
        headers={"Ocp-Apim-Subscription-Key": key},
        json={
            "kind": "PiiEntityRecognition",
            "parameters": {
                "modelVersion": "latest",
                "loggingOptOut": True,
                # Offsets in code points, which is how Python indexes str.
                "stringIndexType": "UnicodeCodePoint",
            },
            "analysisInput": {"documents": [{"id": "1", "language": "en", "text": text}]},
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json()["results"]
    if results.get("errors"):
        raise RuntimeError(f"PII detection error: {results['errors'][0].get('error', {}).get('code')}")
    return results["documents"][0].get("entities", [])


def _redact(text: str, entities: list[dict]) -> str:
    # Replace from the end so earlier offsets stay valid.
    for entity in sorted(entities, key=lambda e: e["offset"], reverse=True):
        start, end = entity["offset"], entity["offset"] + entity["length"]
        label = f"[{entity['category']}]"
        if text[start:end] == entity["text"]:
            text = text[:start] + label + text[end:]
        else:
            text = text.replace(entity["text"], label)
    return text


def redact_pii(text: str) -> PiiResult:
    """Return the text with personal identifiers replaced by category labels."""
    s = _settings()
    if not (s["enabled"] and s["endpoint"] and s["key"]) or not text:
        return PiiResult(text)
    try:
        with span("pii.detect"):
            entities = _detect(text, s["endpoint"], s["key"])
    except (httpx.HTTPError, KeyError, ValueError, RuntimeError) as exc:
        redis_client.record("guardrails", "pii_check_failed")
        # The exception text never includes the question.
        logger.warning("PII detection unavailable (%s)", type(exc).__name__)
        if s["fail_closed"]:
            raise InputRejected(
                "Your question could not be checked right now. Please try again shortly.",
                status_code=503,
            ) from exc
        return PiiResult(text)

    found = [
        e for e in entities
        if e.get("category", "").lower() not in s["ignored"]
        and e.get("confidenceScore", 0) >= s["min_confidence"]
        and e.get("text")
    ]
    if not found:
        return PiiResult(text)
    categories = sorted({e["category"] for e in found})
    redis_client.record("guardrails", "pii_redacted")
    logger.info("Redacted PII from a question: %s", ", ".join(categories))
    return PiiResult(_redact(text, found), categories)
