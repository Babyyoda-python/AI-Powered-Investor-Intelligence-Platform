"""Input guardrails: validate and normalise everything a user sends us.

Rejected input raises InputRejected, which the API turns into a 400/413
with a message that is safe to show the user.
"""

import os
import re
import unicodedata

MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
MIN_YEAR, MAX_YEAR = 1990, 2100

# Letters, digits, spaces and the punctuation real company names use
# ("AT&T", "McDonald's", "Coca-Cola Co.").
_COMPANY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .&'\-]{0,63}$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InputRejected(ValueError):
    """User input failed a guardrail. `status_code` is the HTTP status to return."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def clean_text(value: str) -> str:
    """Normalise Unicode and drop control characters (newlines and tabs are kept)."""
    return _CONTROL_RE.sub("", unicodedata.normalize("NFKC", value)).strip()


def validate_question(question: str) -> str:
    question = clean_text(question or "")
    if not question:
        raise InputRejected("Please enter a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise InputRejected(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    return question


def validate_company(company: str | None) -> str | None:
    if company is None:
        return None
    company = clean_text(company)
    if not company:
        return None
    if not _COMPANY_RE.match(company):
        raise InputRejected(
            "Company names may contain letters, digits, spaces and . & ' - (up to 64 characters)."
        )
    return company


def validate_year(year: int | str | None) -> int | None:
    if year is None or year == "":
        return None
    try:
        value = int(year)
    except (TypeError, ValueError):
        raise InputRejected("Year must be a number.") from None
    if not MIN_YEAR <= value <= MAX_YEAR:
        raise InputRejected(f"Year must be between {MIN_YEAR} and {MAX_YEAR}.")
    return value


def odata_string(value: str) -> str:
    """Quote a value for an Azure AI Search OData filter.

    Single quotes are doubled, the OData escape, so a value can never end
    the string literal and inject filter syntax.
    """
    return "'" + str(value).replace("'", "''") + "'"
