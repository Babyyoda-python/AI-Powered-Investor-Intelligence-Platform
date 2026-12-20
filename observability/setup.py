"""Configure OpenTelemetry once, before the FastAPI app is created.

* APPLICATIONINSIGHTS_CONNECTION_STRING set: the Azure Monitor OpenTelemetry
  distro (GA) exports traces, metrics and logs to Application Insights. It
  also instruments FastAPI (one server span per request) and the HTTP
  clients, so every Azure OpenAI and Azure AI Search call appears as a
  dependency span with its duration and status.
* OTEL_CONSOLE_EXPORTER=true: spans are printed, for local debugging.
* Neither: OpenTelemetry stays a no-op.
"""

import logging
import os

logger = logging.getLogger("invint.observability")

SERVICE_NAME = "invint-api"
_configured = False


def app_version() -> str:
    return os.getenv("APP_VERSION", "dev")


def configure_observability() -> str:
    """Set up exporters. Returns the mode: "azure-monitor", "console" or "off"."""
    global _configured
    if _configured:
        return os.environ.get("INVINT_OBSERVABILITY_MODE", "off")
    _configured = True

    # Health checks and static files would flood the traces.
    os.environ.setdefault("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", "health,static")
    os.environ.setdefault("OTEL_SERVICE_NAME", SERVICE_NAME)
    resource_attributes = f"service.version={app_version()}"
    existing = os.environ.get("OTEL_RESOURCE_ATTRIBUTES")
    os.environ["OTEL_RESOURCE_ATTRIBUTES"] = f"{existing},{resource_attributes}" if existing else resource_attributes

    mode = "off"
    if os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):
        from azure.monitor.opentelemetry import configure_azure_monitor

        configure_azure_monitor(
            # Our loggers only; the Azure SDKs' own HTTP logging stays out.
            logger_name="invint",
            enable_live_metrics=True,
        )
        mode = "azure-monitor"
    elif os.getenv("OTEL_CONSOLE_EXPORTER", "").lower() in ("1", "true", "yes"):
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

        provider = TracerProvider(resource=Resource.create())
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        mode = "console"

    os.environ["INVINT_OBSERVABILITY_MODE"] = mode
    logging.getLogger("invint").setLevel(logging.INFO)
    logger.info("Observability: %s (version %s)", mode, app_version())
    return mode


def instrument_app(app) -> None:
    """Server spans for FastAPI when an exporter is configured.

    The Azure Monitor distro instruments FastAPI apps created after it is
    configured; this covers the console mode and apps created earlier.
    """
    if os.environ.get("INVINT_OBSERVABILITY_MODE", "off") == "off":
        return
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    if not getattr(app, "_is_instrumented_by_opentelemetry", False):
        FastAPIInstrumentor.instrument_app(app)
