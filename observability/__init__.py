"""Observability (principle 4): one trace per request, with what it cost.

setup    configure OpenTelemetry: Azure Monitor (Application Insights) when
         APPLICATIONINSIGHTS_CONNECTION_STRING is set, console for local
         debugging, otherwise off (no-op, no overhead)
tracing  span helpers, LLM usage and cost, cache/guardrail events, versions

See docs/architecture/low-level-architecture/observability.md.
"""
