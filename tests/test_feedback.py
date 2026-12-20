"""User feedback loop: rate an answer, store it, evict bad cache entries,
summarise, and export thumbs-down answers as draft eval tasks.

Ratings go to an in-memory SQLite database (the table is SQLAlchemy Core, so
the same code runs on PostgreSQL); answer records use the real Redis."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import routes.feedback as feedback_route
from cache.semantic_cache import SemanticCache
from evals import feedback_export
from feedback import answers
from feedback.store import create_feedback_table, feedback_summary, thumbs_down
from guardrails.errors import register_error_handlers
from guardrails.pii import PiiResult


@pytest.fixture
def engine(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    create_feedback_table(engine)
    monkeypatch.setattr(feedback_route, "get_engine", lambda: engine)
    return engine


@pytest.fixture
def client(engine, monkeypatch):
    # No Azure AI Language in tests: a fake that redacts e-mail addresses.
    monkeypatch.setattr(feedback_route, "redact_pii", lambda text: PiiResult(
        text=text.replace("jane@example.com", "[Email]"), categories=["Email"] if "jane@" in text else []))
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(feedback_route.router, prefix="/api")
    return TestClient(app, raise_server_exceptions=False)


def answer_record(**overrides):
    record = {
        "question": "What were Apple's total net sales in fiscal 2024?",
        "answer": "Apple's total net sales were $391,035 million.",
        "company": "Apple",
        "year": 2024,
        "contexts": ["|Total net sales|$ 391,035|"],
        "semantic_hit": False,
        "cache_key": None,
        "trace_id": "ab" * 16,
        "prompt_version": "p1",
        "data_version": 3,
        "app_version": "test",
    }
    return {**record, **overrides}


def rate(client, answer_id, rating, **extra):
    return client.post("/api/feedback", json={"answer_id": answer_id, "rating": rating, **extra})


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("body, message", [
    ({"answer_id": "not-an-id", "rating": "up"}, "Unknown answer"),
    ({"answer_id": "a" * 32, "rating": "meh"}, "Rating must be"),
    ({"answer_id": "a" * 32, "rating": "down", "reason": "hate it"}, "Unknown reason"),
    ({"answer_id": "a" * 32, "rating": "down", "comment": "x" * 1001}, "limited to 1000"),
])
def test_bad_feedback_is_rejected(client, body, message):
    response = client.post("/api/feedback", json=body)
    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_unknown_or_expired_answer_gets_410(client, redis_conn):
    response = rate(client, "f" * 32, "up")
    assert response.status_code == 410
    assert "no longer be rated" in response.json()["detail"]


def test_answer_records_expire(redis_conn, monkeypatch):
    monkeypatch.setenv("FEEDBACK_WINDOW_HOURS", "1")
    answer_id = answers.remember_answer(answer_record())
    assert answers.is_answer_id(answer_id)
    assert 3500 < redis_conn.ttl(answers._key(answer_id)) <= 3600
    assert answers.load_answer(answer_id)["question"].startswith("What were Apple")


def test_without_redis_answers_have_no_id(monkeypatch):
    monkeypatch.setattr(answers.redis_client, "get_redis", lambda: None)
    assert answers.remember_answer(answer_record()) is None
    assert answers.load_answer("a" * 32) is None


# ---------------------------------------------------------------- storing

def test_thumbs_up_is_stored_with_the_answer_details(client, engine, redis_conn):
    answer_id = answers.remember_answer(answer_record())
    response = rate(client, answer_id, "up", reason="incorrect")
    assert response.status_code == 201
    assert response.json()["cache_evicted"] is False

    summary = feedback_summary(engine)
    assert summary["up"] == 1 and summary["down"] == 0 and summary["satisfaction"] == 1.0
    assert summary["by_prompt_version"] == {"p1": {"up": 1, "down": 0}}
    assert thumbs_down(engine) == []
    from cache import redis_client
    assert redis_client.stats()["layers"]["feedback"] == {"up": 1}


def test_latest_rating_wins(client, engine, redis_conn):
    answer_id = answers.remember_answer(answer_record())
    first = rate(client, answer_id, "up").json()["feedback_id"]
    second = rate(client, answer_id, "down", reason="incomplete").json()["feedback_id"]
    assert first == second
    summary = feedback_summary(engine)
    assert (summary["up"], summary["down"]) == (0, 1)
    assert summary["down_reasons"] == {"incomplete": 1}
    [row] = thumbs_down(engine)
    assert row["question"].startswith("What were Apple") and row["trace_id"] == "ab" * 16
    assert row["contexts"] == ["|Total net sales|$ 391,035|"] and row["data_version"] == "3"


def test_comment_is_pii_redacted_and_cleaned(client, engine, redis_conn):
    answer_id = answers.remember_answer(answer_record())
    rate(client, answer_id, "down", reason="other", comment="Email me at jane@example.com\x00 please")
    [row] = thumbs_down(engine)
    assert "jane@example.com" not in row["comment"]
    assert "[Email]" in row["comment"] and "\x00" not in row["comment"]


def test_thumbs_down_evicts_the_semantic_cache_entry(client, redis_conn, fake_embeddings):
    cache = SemanticCache(fake_embeddings)
    question = "What were Apple's total net sales in fiscal 2024?"
    key = cache.store(question, "Wrong: $1 million.", "Apple", 2024)
    assert key and redis_conn.exists(key)

    answer_id = answers.remember_answer(answer_record(cache_key=key, answer="Wrong: $1 million."))
    response = rate(client, answer_id, "down", reason="incorrect")
    assert response.json()["cache_evicted"] is True
    assert not redis_conn.exists(key)
    assert cache.lookup(question, "Apple", 2024) is None


def test_evict_only_touches_semantic_cache_keys(redis_conn):
    redis_conn.set("someone-elses-key", "1")
    assert SemanticCache.evict("someone-elses-key") is False
    assert redis_conn.get("someone-elses-key") == b"1"
    redis_conn.delete("someone-elses-key")


def test_summary_validates_days(client, engine):
    assert client.get("/api/feedback/summary?days=0").status_code == 400
    body = client.get("/api/feedback/summary?days=7").json()
    assert body == {"days": 7, "up": 0, "down": 0, "satisfaction": None,
                    "down_reasons": {}, "by_prompt_version": {}}
    assert "incorrect" in client.get("/api/feedback/reasons").json()


# ---------------------------------------------------------------- chat gives an answer_id

def test_chat_answers_carry_an_answer_id(monkeypatch, redis_conn):
    import llm.azure_openai as llm
    import routes.chat as chat
    import vectorstore.azure_ai_search as search

    stored = {}

    class FakeCache:
        def __init__(self, *_):
            pass

        def lookup(self, *_, **__):
            return None

        def store(self, question, answer, company=None, year=None):
            stored["question"] = question
            return "sem-key-1"

    class FakeSearchClient:
        _index_name = "idx"

        def search(self, search_text, **kwargs):
            return [{"content": "|Total net sales|$ 391,035|"}]

    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Total net sales were $391,035 million."),
                                 finish_reason="stop")],
        usage=None, model="m")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion)))
    monkeypatch.setattr(llm, "get_openai_client", lambda: client)
    monkeypatch.setattr(chat, "SemanticCache", FakeCache)
    monkeypatch.setattr(chat, "get_embeddings", lambda: SimpleNamespace(embed_query=lambda t: [0.1]))
    monkeypatch.setattr(chat, "AzureAISearchVectorStore", lambda **_: SimpleNamespace(client=FakeSearchClient()))
    monkeypatch.setattr(search, "search_chunks", search.search_chunks.__wrapped__)
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "chat-deployment")

    result = chat.chat(chat.ChatRequest(question="What were Apple's total net sales in fiscal 2024?",
                                        company="Apple", year=2024))
    record = answers.load_answer(result["answer_id"])
    assert record["answer"] == result["answer"]
    assert record["cache_key"] == "sem-key-1"
    assert record["contexts"] == ["|Total net sales|$ 391,035|"]
    assert record["prompt_version"] and record["semantic_hit"] is False


# ---------------------------------------------------------------- export to evals

@pytest.mark.parametrize("overrides, triage", [
    ({"semantic_hit": True}, "from_cache"),
    ({"answer": "The provided reports do not contain that information."}, "retrieval_or_missing_data"),
    ({"answer": "Total net sales were $512,000 million."}, "not_grounded"),
    ({}, "check_answer"),
])
def test_triage_suggestion(overrides, triage):
    assert feedback_export.suggest_triage(answer_record(**overrides)) == triage


def test_export_writes_draft_tasks_outside_the_eval_set(client, engine, redis_conn, tmp_path):
    good = answers.remember_answer(answer_record())
    bad = answers.remember_answer(answer_record(answer="Total net sales were $512,000 million."))
    rate(client, good, "up")
    rate(client, bad, "down", reason="incorrect", comment="wrong number")

    path = feedback_export.export(engine, days=30, out_dir=tmp_path)
    [task] = [json.loads(line) for line in path.read_text().splitlines()]
    assert task["id"].startswith("feedback-") and task["facts"] == []
    assert task["question"].startswith("What were Apple") and task["company"] == "Apple"
    assert task["review"]["suggested_triage"] == "not_grounded"
    assert task["review"]["reason"] == "incorrect" and task["review"]["trace_id"] == "ab" * 16
    # The runner only loads datasets/*.jsonl, never candidates/.
    assert feedback_export.OUT_DIR.parent.name == "datasets"
    assert feedback_export.OUT_DIR.name == "candidates"


def test_export_with_no_thumbs_down(engine, tmp_path):
    assert feedback_export.export(engine, days=30, out_dir=tmp_path) is None
