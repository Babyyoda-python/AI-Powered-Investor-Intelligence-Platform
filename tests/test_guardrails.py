import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jinja2 import Environment, FileSystemLoader, select_autoescape

import guardrails.uploads as uploads
from guardrails.inputs import (
    MAX_QUESTION_CHARS,
    InputRejected,
    odata_string,
    validate_company,
    validate_question,
    validate_year,
)
from guardrails.outputs import MAX_ITEM_CHARS, MAX_LIST_ITEMS, sanitize_metrics
from guardrails.uploads import safe_pdf_name, save_pdf_upload

PDF = b"%PDF-1.7\n" + b"x" * 100


# ---------------------------------------------------------------- inputs

def test_question_validation():
    assert validate_question("  What was revenue?\x00 ") == "What was revenue?"
    with pytest.raises(InputRejected):
        validate_question("   ")
    with pytest.raises(InputRejected):
        validate_question("a" * (MAX_QUESTION_CHARS + 1))


@pytest.mark.parametrize("name", ["Apple", "AT&T", "McDonald's", "Coca-Cola Co.", "3M"])
def test_company_accepts_real_names(name):
    assert validate_company(name) == name


@pytest.mark.parametrize("name", ["Apple)", "x;DROP", "<script>", "-lead", "a" * 65, "Apple\nInc"])
def test_company_rejects_other_characters(name):
    with pytest.raises(InputRejected):
        validate_company(name)


def test_year_validation():
    assert validate_year("2024") == 2024
    assert validate_year(None) is None
    for bad in ("twenty", 1800, 2500):
        with pytest.raises(InputRejected):
            validate_year(bad)


def test_odata_string_escapes_quotes():
    assert odata_string("McDonald's") == "'McDonald''s'"


def test_search_filter_cannot_be_injected():
    from vectorstore.azure_ai_search import search_chunks

    seen = {}

    class FakeClient:
        def search(self, search_text, top, filter=None):
            seen["filter"] = filter
            return []

    # Passes the character check, but its quote must stay inside the literal.
    search_chunks.__wrapped__(FakeClient(), "idx", "q", "x' or company eq 'y", 2024, 5)
    assert seen["filter"] == "company eq 'x'' or company eq ''y' and year eq '2024'"

    with pytest.raises(InputRejected):
        search_chunks.__wrapped__(FakeClient(), "idx", "q", "x') or (1 eq 1", 2024, 5)


# ---------------------------------------------------------------- uploads

@pytest.mark.parametrize("raw, expected", [
    ("2024_Apple.pdf", "2024_Apple.pdf"),
    ("2024_AnnualReport_Apple.PDF", "2024_AnnualReport_Apple.pdf"),
    ("../../2024_Apple.pdf", "2024_Apple.pdf"),
    ("..\\..\\2024_Apple.pdf", "2024_Apple.pdf"),
    ("C:\\Users\\me\\2024_Apple.pdf", "2024_Apple.pdf"),
    ("2024 Apple.pdf", "2024_Apple.pdf"),
])
def test_safe_pdf_name_strips_directories(raw, expected):
    assert safe_pdf_name(raw) == expected


@pytest.mark.parametrize("raw", ["../../app.py", "report.pdf", "Apple_2024.pdf", "2024_.pdf", "1800_Apple.pdf", "2024_Ap$ple.pdf", "", None])
def test_safe_pdf_name_rejects(raw):
    with pytest.raises(InputRejected):
        safe_pdf_name(raw)


def test_save_rejects_non_pdf_content_and_keeps_existing_file(tmp_path):
    existing = tmp_path / "2024_Apple.pdf"
    existing.write_bytes(PDF)
    with pytest.raises(InputRejected, match="not a valid PDF"):
        save_pdf_upload(io.BytesIO(b"MZ\x90\x00 not a pdf"), "2024_Apple.pdf", tmp_path)
    assert existing.read_bytes() == PDF
    assert list(tmp_path.iterdir()) == [existing]  # no partial file left behind


def test_save_enforces_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_UPLOAD_MB", 1)
    big = io.BytesIO(PDF + b"x" * (2 * 1024 * 1024))
    with pytest.raises(InputRejected) as exc:
        save_pdf_upload(big, "2024_Apple.pdf", tmp_path)
    assert exc.value.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_save_writes_inside_upload_dir(tmp_path):
    path = save_pdf_upload(io.BytesIO(PDF), "../../2024_Apple.pdf", tmp_path / "raw")
    assert path == (tmp_path / "raw" / "2024_Apple.pdf").resolve()
    assert path.read_bytes() == PDF


# ---------------------------------------------------------------- outputs

def test_sanitize_metrics_bounds_and_normalises():
    raw = {
        "revenue": "  $391,035\n million ",
        "net_income": "null",
        "risk_factors": "- Supply chain\n- Regulation\n\n",  # one string, not a list
        "growth_drivers": [f"driver {i}" for i in range(20)] + ["x" * 2000],
        "unexpected_field": "dropped",
    }
    clean = sanitize_metrics(raw)
    assert clean["revenue"] == "$391,035 million"
    assert clean["net_income"] is None
    assert clean["risk_factors"] == ["Supply chain", "Regulation"]  # not one item per character
    assert len(clean["growth_drivers"]) == MAX_LIST_ITEMS
    assert "unexpected_field" not in clean
    assert all(len(i) <= MAX_ITEM_CHARS for i in sanitize_metrics({"growth_drivers": ["y" * 2000]})["growth_drivers"])


def test_dashboard_escapes_model_text():
    env = Environment(loader=FileSystemLoader("templates"), autoescape=select_autoescape(["html"]))
    evil = '</script><script>alert(1)</script>"'
    html = env.get_template("dashboard.html").render(
        request=None,
        metrics=[{"company": "Apple", "year": 2024, "revenue": evil, "net_income": None,
                  "operating_income": None, "cash_flow": None, "total_assets": None,
                  "total_liabilities": None, "risk_factors": evil, "growth_drivers": "ok"}],
        total_companies=1, total_reports=1,
    )
    assert "<script>alert(1)" not in html
    assert "escapeHtml(driver)" in html and "escapeHtml(risk)" in html


# ---------------------------------------------------------------- API

@pytest.fixture
def client():
    import app as app_module
    return TestClient(app_module.app, raise_server_exceptions=False)


def test_chat_rejects_bad_input_with_readable_message(client):
    r = client.post("/api/chat", json={"question": "   "})
    assert r.status_code == 400 and r.json() == {"detail": "Please enter a question."}

    r = client.post("/api/chat", json={"question": "Revenue?", "company": "Apple", "year": 1800})
    assert r.status_code == 400 and "Year must be between" in r.json()["detail"]

    r = client.post("/api/chat", json={})
    assert r.status_code == 400 and r.json()["detail"] == "Missing field: question"


def test_unhandled_errors_hide_details(client, monkeypatch):
    import routes.chat as chat

    def boom(*_, **__):
        raise RuntimeError("connection string with secret-password-123")

    monkeypatch.setattr(chat, "get_embeddings", boom)
    r = client.post("/api/chat", json={"question": "Revenue?"})
    assert r.status_code == 500
    body = r.json()
    assert "secret-password-123" not in r.text
    assert body["error_id"] in body["detail"]


def test_upload_rejects_traversal_and_non_pdf(client, monkeypatch, tmp_path):
    import routes.ingestion as ingestion

    monkeypatch.setattr(ingestion, "UPLOAD_DIR", str(tmp_path))
    ingested = []
    monkeypatch.setattr(ingestion, "ingest_document", lambda **kw: ingested.append(kw["pdf_path"]))
    monkeypatch.setattr(ingestion, "get_embeddings", lambda: None)
    monkeypatch.setattr(ingestion, "AzureAISearchVectorStore", lambda **_: None)

    r = client.post("/api/upload", files={"file": ("../../app.py", b"print('x')", "text/plain")})
    assert r.status_code == 400 and r.json()["detail"] == "Only PDF files can be uploaded."

    r = client.post("/api/upload", files={"file": ("2024_Apple.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400 and r.json()["detail"] == "The file is not a valid PDF."
    assert ingested == []

    r = client.post("/api/upload", files={"file": ("../../2024_Apple.pdf", PDF, "application/pdf")})
    assert r.status_code == 200 and r.json()["file_name"] == "2024_Apple.pdf"
    assert ingested == [str((tmp_path / "2024_Apple.pdf").resolve())]
    assert Path(ingested[0]).read_bytes() == PDF
