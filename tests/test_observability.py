"""Observability: spans, attributes, cost and trace IDs (in-memory exporter)."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import observability.setup as setup
import observability.tracing as tracing

_EXPORTER = InMemorySpanExporter()
_READER = InMemoryMetricReader()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
trace.set_tracer_provider(_provider)
metrics.set_meter_provider(MeterProvider(metric_readers=[_READER]))

QUESTION = "What were Apple's total net sales in fiscal 2024?"


@pytest.fixture
def spans(monkeypatch):
    _EXPORTER.clear()
    for name in ("LLM_PRICE_INPUT_PER_1M", "LLM_PRICE_OUTPUT_PER_1M", "LLM_PRICE_CACHED_INPUT_PER_1M"):
        monkeypatch.delenv(name, raising=False)
    yield lambda: {s.name: s for s in _EXPORTER.get_finished_spans()}


def completion(prompt=1200, cached=1024, output=80, finish="stop", content="Total net sales were $391,035 million."):
    return ChatCompletion.model_validate({
        "id": "1", "object": "chat.completion", "created": 0, "model": "gpt-4o-2024-11-20",
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output,
                  "prompt_tokens_details": {"cached_tokens": cached}},
    })


def set_prices(monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_1M", "2.50")
    monkeypatch.setenv("LLM_PRICE_CACHED_INPUT_PER_1M", "1.25")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_PER_1M", "10")


# ---------------------------------------------------------------- cost

def test_cost_uses_cached_price_and_is_off_without_prices(monkeypatch):
    assert tracing.estimate_cost(1200, 80, 1024) is None
    set_prices(monkeypatch)
    # 176 uncached × 2.50 + 1024 cached × 1.25 + 80 output × 10, per million
    assert tracing.estimate_cost(1200, 80, 1024) == pytest.approx((176 * 2.5 + 1024 * 1.25 + 80 * 10) / 1e6)
    monkeypatch.delenv("LLM_PRICE_CACHED_INPUT_PER_1M")
    assert tracing.estimate_cost(1200, 80, 1024) == pytest.approx((1200 * 2.5 + 80 * 10) / 1e6)


def test_request_cost_adds_up_llm_calls(monkeypatch, spans):
    set_prices(monkeypatch)
    token = tracing.start_request_cost()
    with tracing.span("request"):
        tracing.record_llm_response(completion(), "chat", "chat-deployment")
        tracing.record_llm_response(completion(), "chat", "chat-deployment")
    one = tracing.estimate_cost(1200, 80, 1024)
    assert tracing.finish_request_cost(token) == pytest.approx(2 * one)
    assert tracing.finish_request_cost(tracing.start_request_cost()) is None  # nothing priced


# ---------------------------------------------------------------- LLM span

def test_llm_call_span_has_genai_attributes(monkeypatch, spans):
    import llm.azure_openai as llm

    set_prices(monkeypatch)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion())))
    monkeypatch.setattr(llm, "get_openai_client", lambda: client)
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-deployment")

    assert llm.get_chat_completion("system prompt", "user prompt").startswith("Total net sales")
    span = spans()["chat chat-deployment"]
    a = span.attributes
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "azure.ai.openai"
    assert a["gen_ai.request.model"] == "chat-deployment"
    assert a["gen_ai.response.model"] == "gpt-4o-2024-11-20"
    assert a["gen_ai.usage.input_tokens"] == 1200
    assert a["gen_ai.usage.output_tokens"] == 80
    assert a["gen_ai.usage.cache_read.input_tokens"] == 1024
    assert a["gen_ai.response.finish_reasons"] == ("stop",)
    assert a["invint.llm.cost_usd"] == pytest.approx(tracing.estimate_cost(1200, 80, 1024))
    assert a["invint.prompt.version"] == tracing.prompt_version("system prompt")


def test_token_metrics_split_cached_and_output(monkeypatch, spans):
    tracing.record_llm_response(completion(prompt=500, cached=0, output=20), "chat", "metric-test")
    data = _READER.get_metrics_data()
    points = [
        (dict(p.attributes), p.value)
        for rm in data.resource_metrics for sm in rm.scope_metrics for m in sm.metrics
        if m.name == "invint.llm.tokens" for p in m.data.data_points
    ]
    mine = {a["gen_ai.token.type"]: v for a, v in points if a["gen_ai.request.model"] == "metric-test"}
    assert mine == {"input": 500, "cached_input": 0, "output": 20}


# ---------------------------------------------------------------- chat trace

def test_chat_request_trace_has_steps_versions_and_no_text(monkeypatch, spans):
    import llm.azure_openai as llm
    import routes.chat as chat
    import vectorstore.azure_ai_search as search

    class NoCache:
        def __init__(self, *_):
            pass

        def lookup(self, *_, **__):
            from cache import redis_client
            redis_client.record("semantic", "misses")

        def store(self, *_, **__):
            pass

    class FakeSearchClient:
        _index_name = "idx"

        def search(self, search_text, **kwargs):
            return [{"content": "|Total net sales|$ 391,035|"}, {"content": "other"}]

    class Embeddings:
        def embed_query(self, text):
            return [0.1, 0.2]

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion())))
    monkeypatch.setattr(llm, "get_openai_client", lambda: client)
    monkeypatch.setattr(chat, "SemanticCache", NoCache)
    monkeypatch.setattr(chat, "get_embeddings", lambda: Embeddings())
    monkeypatch.setattr(chat, "AzureAISearchVectorStore", lambda **_: SimpleNamespace(client=FakeSearchClient()))
    monkeypatch.setattr(search, "search_chunks", search.search_chunks.__wrapped__)
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-deployment")

    with tracing.span("POST /api/chat"):
        result = chat.chat(chat.ChatRequest(question=QUESTION, company="Apple", year=2024))
    assert "391,035" in result["answer"]

    got = spans()
    assert {"POST /api/chat", "retrieval", "search", "chat chat-deployment"} <= set(got)
    request = got["POST /api/chat"].attributes
    assert request["invint.company"] == "Apple" and request["invint.year"] == 2024
    assert request["invint.question.fingerprint"] == tracing.text_fingerprint(QUESTION)
    assert request["invint.prompt.version"] == tracing.prompt_version(chat.CHAT_SYSTEM_PROMPT)
    assert request["invint.cache.semantic_hit"] is False
    assert "invint.data.version" in request
    assert any(e.name == "semantic.misses" for e in got["POST /api/chat"].events)
    assert got["retrieval"].attributes["invint.retrieval.chunks"] == 2
    assert got["search"].attributes["invint.search.mode"] == "hybrid"
    assert got["search"].attributes["invint.search.results"] == 2
    assert got["search"].attributes["invint.search.filter.company"] is True
    # Parent/child: every step belongs to the request's trace.
    trace_ids = {s.context.trace_id for s in got.values()}
    assert len(trace_ids) == 1

    # Privacy: no question or answer text anywhere in the trace.
    for span in got.values():
        values = [str(v) for v in span.attributes.values()]
        values += [str(v) for e in span.events for v in e.attributes.values()]
        assert not any("net sales" in v.lower() for v in values), span.name


# ---------------------------------------------------------------- request middleware

def _traced_app():
    """A small app with the real middleware and error handlers, instrumented."""
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    import app as app_module
    from guardrails.errors import register_error_handlers

    app = FastAPI()
    register_error_handlers(app)
    app.middleware("http")(app_module.trace_request)

    @app.get("/priced")
    def priced():
        tracing.record_llm_response(completion(), "chat", "chat-deployment")
        return {"ok": True}

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret internal detail")

    FastAPIInstrumentor.instrument_app(app, tracer_provider=_provider)
    return app


def test_response_has_trace_id_and_request_cost(monkeypatch, spans):
    set_prices(monkeypatch)
    response = TestClient(_traced_app()).get("/priced")
    assert response.status_code == 200
    trace_id = response.headers["X-Trace-Id"]
    server = next(s for s in spans().values() if s.kind == trace.SpanKind.SERVER)
    assert format(server.context.trace_id, "032x") == trace_id
    assert server.attributes["invint.request.cost_usd"] == pytest.approx(tracing.estimate_cost(1200, 80, 1024))


def test_error_id_is_findable_in_the_trace(spans):
    response = TestClient(_traced_app(), raise_server_exceptions=False).get("/boom")
    assert response.status_code == 500
    error_id = response.json()["error_id"]
    assert "secret internal detail" not in response.text
    tagged = [s for s in spans().values() if s.attributes.get("invint.error_id") == error_id]
    assert tagged, "error ID not recorded on any span"


# ---------------------------------------------------------------- setup

def test_setup_modes(monkeypatch):
    import os
    # configure_observability() writes OTEL_* variables: use a throwaway copy.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    calls = []
    monkeypatch.setattr(setup, "_configured", False)
    monkeypatch.delenv("APPLICATIONINSIGHTS_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("OTEL_CONSOLE_EXPORTER", raising=False)
    monkeypatch.delenv("INVINT_OBSERVABILITY_MODE", raising=False)
    assert setup.configure_observability() == "off"

    import azure.monitor.opentelemetry as distro
    monkeypatch.setattr(distro, "configure_azure_monitor", lambda **kw: calls.append(kw))
    monkeypatch.setattr(setup, "_configured", False)
    monkeypatch.setenv("APPLICATIONINSIGHTS_CONNECTION_STRING", "InstrumentationKey=00000000-0000-0000-0000-000000000000")
    monkeypatch.setenv("APP_VERSION", "abc123")
    assert setup.configure_observability() == "azure-monitor"
    assert calls and calls[0]["logger_name"] == "invint"
    assert "service.version=abc123" in os.environ["OTEL_RESOURCE_ATTRIBUTES"]
    assert "health" in os.environ["OTEL_PYTHON_FASTAPI_EXCLUDED_URLS"]
