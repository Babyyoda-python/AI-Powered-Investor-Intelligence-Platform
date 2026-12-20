"""PII guardrail: identifiers are redacted from chat questions."""

import httpx
import pytest

import guardrails.pii as pii
from guardrails.inputs import InputRejected

QUESTION = "Email me at jane@example.com about Apple's 2024 revenue, Tim Cook said 5%."


def entity(text, category, score=0.9, question=QUESTION):
    return {"text": text, "category": category, "offset": question.index(text),
            "length": len(text), "confidenceScore": score}


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("AZURE_LANGUAGE_ENDPOINT", "https://lang.cognitiveservices.azure.com/")
    monkeypatch.setenv("AZURE_LANGUAGE_KEY", "test-key")
    for name in ("PII_GUARDRAIL_ENABLED", "PII_IGNORE_CATEGORIES", "PII_MIN_CONFIDENCE", "PII_FAIL_MODE"):
        monkeypatch.delenv(name, raising=False)


def test_off_when_not_configured(monkeypatch):
    monkeypatch.delenv("AZURE_LANGUAGE_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_LANGUAGE_KEY", raising=False)
    monkeypatch.setattr(pii, "_detect", lambda *a: pytest.fail("must not call the service"))
    assert pii.redact_pii(QUESTION).text == QUESTION
    assert not pii.is_configured()


def test_request_matches_the_ga_api(configured, monkeypatch):
    sent = {}

    def fake_post(url, params, headers, json, timeout):
        sent.update(url=url, params=params, headers=headers, json=json)
        body = {"kind": "PiiEntityRecognitionResults", "results": {"documents": [
            {"id": "1", "redactedText": "", "entities": [entity("jane@example.com", "Email")], "warnings": []}
        ], "errors": [], "modelVersion": "2024-11-01"}}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(pii.httpx, "post", fake_post)
    result = pii.redact_pii(QUESTION)
    assert sent["url"] == "https://lang.cognitiveservices.azure.com/language/:analyze-text"
    assert sent["params"] == {"api-version": "2024-11-01"}
    assert "preview" not in sent["params"]["api-version"]
    assert sent["headers"] == {"Ocp-Apim-Subscription-Key": "test-key"}
    assert sent["json"]["kind"] == "PiiEntityRecognition"
    assert sent["json"]["parameters"]["stringIndexType"] == "UnicodeCodePoint"
    assert sent["json"]["parameters"]["loggingOptOut"] is True
    assert result.text == QUESTION.replace("jane@example.com", "[Email]")
    assert result.categories == ["Email"]


def test_names_companies_and_dates_are_kept(configured, monkeypatch):
    monkeypatch.setattr(pii, "_detect", lambda *a: [
        entity("jane@example.com", "Email"),
        entity("Apple", "Organization"),
        entity("2024", "Date"),
        entity("Tim Cook", "Person"),
    ])
    result = pii.redact_pii(QUESTION)
    assert result.text == "Email me at [Email] about Apple's 2024 revenue, Tim Cook said 5%."
    assert result.categories == ["Email"]


def test_low_confidence_matches_are_kept(configured, monkeypatch):
    monkeypatch.setattr(pii, "_detect", lambda *a: [entity("5%", "CreditCardNumber", score=0.2)])
    assert pii.redact_pii(QUESTION).categories == []


def test_several_entities_and_unicode_offsets(configured, monkeypatch):
    question = "Café owner: call +1 425 555 0100 or wire IBAN DE89370400440532013000."
    monkeypatch.setattr(pii, "_detect", lambda *a: [
        entity("+1 425 555 0100", "PhoneNumber", question=question),
        entity("DE89370400440532013000", "InternationalBankingAccountNumber", question=question),
    ])
    result = pii.redact_pii(question)
    assert result.text == "Café owner: call [PhoneNumber] or wire IBAN [InternationalBankingAccountNumber]."


def test_offset_mismatch_falls_back_to_text_match(configured, monkeypatch):
    bad = entity("jane@example.com", "Email")
    bad["offset"] += 3
    monkeypatch.setattr(pii, "_detect", lambda *a: [bad])
    assert "jane@example.com" not in pii.redact_pii(QUESTION).text


def test_ignored_categories_are_configurable(configured, monkeypatch):
    monkeypatch.setenv("PII_IGNORE_CATEGORIES", "Organization")
    monkeypatch.setattr(pii, "_detect", lambda *a: [entity("Tim Cook", "Person")])
    assert pii.redact_pii(QUESTION).categories == ["Person"]


def _down(*_):
    raise httpx.ConnectError("unreachable")


def test_fails_open_by_default(configured, monkeypatch):
    monkeypatch.setattr(pii, "_detect", _down)
    assert pii.redact_pii(QUESTION).text == QUESTION


def test_can_fail_closed(configured, monkeypatch):
    monkeypatch.setenv("PII_FAIL_MODE", "closed")
    monkeypatch.setattr(pii, "_detect", _down)
    with pytest.raises(InputRejected) as info:
        pii.redact_pii(QUESTION)
    assert info.value.status_code == 503


def test_chat_never_passes_on_the_raw_identifier(configured, monkeypatch):
    from fastapi.testclient import TestClient
    import routes.chat as chat
    from app import app

    seen = []

    class RecordingCache:
        def __init__(self, *_):
            pass

        def lookup(self, question, **_):
            seen.append(question)

        def store(self, question, answer, **_):
            seen.append(question)

    class RecordingRetriever:
        def __init__(self, *_, **__):
            pass

        def invoke(self, query, **_):
            seen.append(query)
            return []

    def llm(system_prompt, user_prompt):
        seen.append(user_prompt)
        return "Revenue was $391B."

    monkeypatch.setattr(pii, "_detect", lambda *a: [entity("jane@example.com", "Email")])
    monkeypatch.setattr(chat, "SemanticCache", RecordingCache)
    monkeypatch.setattr(chat, "get_embeddings", lambda: None)
    monkeypatch.setattr(chat, "AzureAISearchVectorStore", lambda **_: type("S", (), {"client": None})())
    monkeypatch.setattr(chat, "Retriever", RecordingRetriever)
    monkeypatch.setattr(chat, "get_chat_completion", llm)

    res = TestClient(app).post("/api/chat", json={"question": QUESTION})
    assert res.status_code == 200
    assert res.json()["pii_redacted"] == ["Email"]
    assert len(seen) == 4
    assert all("jane@example.com" not in text and "[Email]" in text for text in seen)
