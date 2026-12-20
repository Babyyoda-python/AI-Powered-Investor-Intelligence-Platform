"""Guardrails: control what the system accepts, does and returns.

inputs   validate questions, company and year; escape search filter values
uploads  PDF-only, size-limited, path-safe report uploads
outputs  normalise and bound extracted KPIs before saving or display
prompts  wrap retrieved text as untrusted, delimited documents
content_filter  turn Azure AI Foundry guardrail blocks into safe 400s
pii      redact personal identifiers from chat questions
errors   safe error responses with an error ID; details only in server logs

See docs/architecture/low-level-architecture/guardrails.md.
"""
