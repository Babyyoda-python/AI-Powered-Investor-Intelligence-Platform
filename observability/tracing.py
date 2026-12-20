"""Span helpers. Safe to call when OpenTelemetry is off (no-op).

Privacy: question and answer text are never recorded. Spans carry sizes,
counts, hashes, versions, tokens and cost, never content.
"""

import contextlib
import contextvars
import hashlib
import os

from opentelemetry import metrics, trace

tracer = trace.get_tracer("invint")
_meter = metrics.get_meter("invint")

_tokens = _meter.create_counter("invint.llm.tokens", unit="{token}", description="Azure OpenAI tokens")
_cost = _meter.create_counter("invint.llm.cost", unit="USD", description="Estimated Azure OpenAI cost")
_events = _meter.create_counter("invint.events", description="Cache, retrieval and guardrail outcomes")


def _clean(attributes: dict) -> dict:
    return {k: v for k, v in attributes.items() if v is not None}


@contextlib.contextmanager
def span(name: str, **attributes):
    """Start a child span of the current request's trace."""
    with tracer.start_as_current_span(name, attributes=_clean(attributes)) as current:
        yield current


def set_attributes(**attributes) -> None:
    current = trace.get_current_span()
    if current.is_recording():
        current.set_attributes(_clean(attributes))


def text_fingerprint(text: str) -> str:
    """Short hash: lets you spot repeated questions without storing them."""
    return hashlib.sha256((text or "").encode()).hexdigest()[:12]


def prompt_version(prompt: str) -> str:
    """Version of a static prompt: changes whenever the prompt text changes."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:8]


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None


def record_event(layer: str, outcome: str, amount: int = 1) -> None:
    """A cache, retrieval or guardrail outcome: span event + metric."""
    attributes = {"invint.layer": layer, "invint.outcome": outcome}
    _events.add(amount, attributes)
    current = trace.get_current_span()
    if current.is_recording():
        current.add_event(f"{layer}.{outcome}", {**attributes, "invint.amount": amount})


def _price(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    try:
        return float(value) if value else None
    except ValueError:
        return None


def estimate_cost(input_tokens: int, output_tokens: int, cached_tokens: int) -> float | None:
    """USD estimate from the deployment's prices, set in the environment.

    LLM_PRICE_INPUT_PER_1M, LLM_PRICE_CACHED_INPUT_PER_1M, LLM_PRICE_OUTPUT_PER_1M
    (USD per million tokens). Prices differ by model, region and agreement,
    so none are built in; without them, cost is not reported.
    """
    input_price, output_price = _price("LLM_PRICE_INPUT_PER_1M"), _price("LLM_PRICE_OUTPUT_PER_1M")
    if input_price is None or output_price is None:
        return None
    cached_price = _price("LLM_PRICE_CACHED_INPUT_PER_1M")
    if cached_price is None:
        cached_price = input_price
    uncached = max(input_tokens - cached_tokens, 0)
    return round((uncached * input_price + cached_tokens * cached_price + output_tokens * output_price) / 1_000_000, 6)


def record_llm_response(response, operation: str, deployment: str | None) -> None:
    """Tokens, cost, model and finish reason on the current LLM span.

    Attribute names follow the OpenTelemetry GenAI conventions.
    """
    usage = getattr(response, "usage", None)
    input_tokens = (getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    output_tokens = (getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    cached_tokens = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    choices = getattr(response, "choices", None) or []
    cost = estimate_cost(input_tokens, output_tokens, cached_tokens)

    set_attributes(**{
        "gen_ai.response.model": getattr(response, "model", None),
        "gen_ai.response.finish_reasons": [c.finish_reason for c in choices if getattr(c, "finish_reason", None)],
        "gen_ai.usage.input_tokens": input_tokens,
        "gen_ai.usage.output_tokens": output_tokens,
        "gen_ai.usage.cache_read.input_tokens": cached_tokens,
        "invint.llm.cost_usd": cost,
    })
    attributes = {"gen_ai.operation.name": operation, "gen_ai.request.model": deployment or "unknown"}
    _tokens.add(input_tokens - cached_tokens, {**attributes, "gen_ai.token.type": "input"})
    _tokens.add(cached_tokens, {**attributes, "gen_ai.token.type": "cached_input"})
    _tokens.add(output_tokens, {**attributes, "gen_ai.token.type": "output"})
    if cost is not None:
        _cost.add(cost, attributes)
        _add_to_request_cost(cost)


# Running cost of the current request: several LLM calls can happen in one
# request (KPI extraction during an upload, the judge in evals). The request
# middleware starts it and puts the total on the request's span.
_request_cost: contextvars.ContextVar[list | None] = contextvars.ContextVar("invint_request_cost", default=None)


def _add_to_request_cost(cost: float) -> None:
    box = _request_cost.get()
    if box is not None:
        box[0] += cost
        box[1] = True


def start_request_cost() -> contextvars.Token:
    return _request_cost.set([0.0, False])


def finish_request_cost(token: contextvars.Token) -> float | None:
    """Total estimated cost of the request, or None if nothing was priced."""
    box = _request_cost.get()
    _request_cost.reset(token)
    return round(box[0], 6) if box and box[1] else None
