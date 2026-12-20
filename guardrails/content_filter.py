"""Azure AI Foundry guardrail results: turn a block into a safe API response.

The model deployment's guardrail (an RAI policy; see
infra/foundry/guardrail-policy.json) runs inside every model call. It
reports a block in one of two ways:

* The prompt was blocked (harm categories, jailbreak, or a document
  attack in retrieved text): the API returns HTTP 400 with error code
  "content_filter". openai raises BadRequestError.
* The answer was blocked: the call succeeds but finish_reason is
  "content_filter". openai's .parse() raises
  ContentFilterFinishReasonError instead.

Either way we raise ContentFiltered, a 400 with a message that is safe to
show, log which categories fired, and count it in Redis stats. Azure bills
filtered requests, so they are worth watching.
"""

import logging

import openai

from cache import redis_client
from guardrails.inputs import InputRejected

logger = logging.getLogger("invint.guardrails")

PROMPT_BLOCKED = (
    "Your request was blocked by the content safety policy. "
    "Please rephrase your question."
)
DOCUMENT_BLOCKED = (
    "A report excerpt needed to answer this was blocked by the content "
    "safety policy, so no answer was generated."
)
ANSWER_BLOCKED = (
    "The answer was withheld by the content safety policy. "
    "Please try a different question."
)


class ContentFiltered(InputRejected):
    """The Azure deployment guardrail blocked the prompt or the answer."""

    def __init__(self, message: str, stage: str, categories: list[str]) -> None:
        super().__init__(message, status_code=400)
        self.stage = stage
        self.categories = categories


def _flagged(results) -> list[str]:
    """Names of the categories Azure flagged in a content filter result."""
    if not isinstance(results, dict):
        return []
    return sorted(
        name for name, value in results.items()
        if isinstance(value, dict) and (value.get("filtered") or value.get("detected"))
    )


def _error_body(exc: openai.APIStatusError) -> dict:
    body = exc.body if isinstance(exc.body, dict) else {}
    # Some SDK versions keep the outer {"error": {...}} wrapper.
    return body.get("error", body) if isinstance(body.get("error"), dict) else body


def is_content_filter_error(exc: Exception) -> bool:
    if not isinstance(exc, openai.BadRequestError):
        return False
    return exc.code == "content_filter" or _error_body(exc).get("code") == "content_filter"


def blocked(stage: str, categories: list[str]) -> ContentFiltered:
    redis_client.record("guardrails", f"{stage}_blocked")
    logger.warning("Content filter blocked the %s: %s", stage, ", ".join(categories) or "unknown")
    if stage == "prompt" and "indirect_attack" in categories:
        # A stored report holds injected instructions: worth an operator's look.
        return ContentFiltered(DOCUMENT_BLOCKED, stage, categories)
    message = PROMPT_BLOCKED if stage == "prompt" else ANSWER_BLOCKED
    return ContentFiltered(message, stage, categories)


def from_prompt_error(exc: openai.BadRequestError) -> ContentFiltered:
    inner = _error_body(exc).get("innererror") or {}
    return blocked("prompt", _flagged(inner.get("content_filter_result")))


def check_response(response) -> None:
    """Raise ContentFiltered if Azure withheld the answer."""
    choice = response.choices[0] if response.choices else None
    if choice is not None and choice.finish_reason == "content_filter":
        results = getattr(choice, "content_filter_results", None)
        if results is None and getattr(choice, "model_extra", None):
            results = choice.model_extra.get("content_filter_results")
        raise blocked("answer", _flagged(results))
