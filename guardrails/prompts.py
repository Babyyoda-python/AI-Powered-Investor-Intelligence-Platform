"""Prompt guardrails: mark retrieved report text as untrusted documents.

Azure AI Foundry's Prompt Shields scan text for document (indirect) attacks,
meaning instructions hidden inside documents the model reads. Azure finds
that text by its delimiters: document content wrapped in triple quotes. We
also keep the <documents> tags that the system prompts tell the model to
treat as data.

A report could contain the delimiters itself and "close" the block early,
so they are neutralised inside the document text first.
"""

import re

_TRIPLE_QUOTES = re.compile(r'"{3,}')
_DOCUMENT_TAGS = re.compile(r"</?\s*documents\s*>", re.IGNORECASE)


def _neutralise(text: str) -> str:
    text = _TRIPLE_QUOTES.sub('"', text)
    return _DOCUMENT_TAGS.sub(lambda m: m.group(0).replace("<", "(").replace(">", ")"), text)


def wrap_documents(text: str) -> str:
    """Return retrieved text as one delimited block of untrusted documents."""
    return f'"""<documents>\n{_neutralise(text)}\n</documents>"""'
