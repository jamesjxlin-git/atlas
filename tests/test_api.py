"""Feature 4: the FastAPI demo service, with stub models and a mocked LLM."""

import json

import pytest
from fastapi.testclient import TestClient

from src.atlas.api import AnswerCache, DailyQuota, Settings, create_app, pubmed_url, visitor_id
from src.atlas.config import AtlasConfig
from src.atlas.generation import GenerationError, OpenAIGenerator
from src.atlas.ingestion import Document
from src.atlas.pipeline import Atlas
from src.atlas.retrieval import Retriever
from src.atlas.reranking import Reranker
from src.atlas.support import LexicalSupportChecker
from test_rag import CharacterEncoding, EmbeddingStub, RerankingStub, response_json, sdk_client, supported_answer

QUOTE = "We recruited 500 university students."


class CountingGenerator(OpenAIGenerator):
    def __init__(self):
        super().__init__(client=sdk_client(response_json(supported_answer())),
                         support_checker=LexicalSupportChecker())
        self.calls = 0

    def _call(self, question, passages):
        self.calls += 1
        return super()._call(question, passages)


@pytest.fixture
def cases_file(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([
        {"query": "Dev question?", "split": "dev", "answerable": True},
        {"query": "Test question?", "split": "test", "answerable": True},
        {"query": "Held out?", "split": "dev", "answerable": False},
    ]))
    return path


def build(cases_file, monkeypatch, *, generator=None, clock=None, **limits):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    generator = generator or CountingGenerator()

    def factory(settings):
        atlas = Atlas(AtlasConfig(context_tokens=1000), retriever=Retriever(model=EmbeddingStub()),
                      reranker=Reranker(model=RerankingStub()), generator=generator,
                      encoding=CharacterEncoding())
        atlas.index_documents([Document(QUOTE, "12345678.txt"), Document("Unrelated text.", "222.txt")])
        return atlas, 2

    settings = Settings(cases_path=cases_file, **limits)
    kwargs = {"clock": clock} if clock else {}
    return TestClient(create_app(settings, atlas_factory=factory, **kwargs)), generator


def test_health_ready_info_and_ui(cases_file, monkeypatch):
    client, _ = build(cases_file, monkeypatch)
    with client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"ready": True}
        info = client.get("/api/info").json()
        assert info["documents"] == 2 and info["generation_enabled"] is True
        assert info["sample_questions"] == ["Dev question?"]  # never test-split questions
        assert "not medical advice" in info["disclaimer"]
        page = client.get("/")
        assert page.status_code == 200 and "<title>Atlas" in page.text


def test_ask_returns_cited_claims_and_caches(cases_file, monkeypatch):
    client, generator = build(cases_file, monkeypatch)
    with client:
        first = client.post("/api/ask", json={"question": "How many students?"}).json()
        assert first["status"] == "answered" and first["cached"] is False
        citation = first["claims"][0]["citations"][0]
        assert citation["quote"] == QUOTE
        assert citation["url"] == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
        assert first["usage"]["input_tokens"] == 100
        again = client.post("/api/ask", json={"question": "  how many STUDENTS "}).json()
        assert again["cached"] is True and again["answer"] == first["answer"]
        assert generator.calls == 1


def test_search_needs_no_model_call(cases_file, monkeypatch):
    client, generator = build(cases_file, monkeypatch)
    with client:
        body = client.post("/api/search", json={"question": "How many students?"}).json()
        assert body["passages"][0]["source"] == "12345678.txt"
        assert generator.calls == 0


def test_per_visitor_and_global_caps(cases_file, monkeypatch):
    client, _ = build(cases_file, monkeypatch, asks_per_visitor=2, asks_per_day=3)
    with client:
        def ask(question, ip):
            return client.post("/api/ask", json={"question": question},
                               headers={"X-Forwarded-For": ip})
        assert ask("How many students one?", "1.1.1.1").status_code == 200
        assert ask("How many students two?", "1.1.1.1").status_code == 200
        blocked = ask("How many students three?", "1.1.1.1")
        assert blocked.status_code == 429 and "Retry-After" in blocked.headers
        # A cached question still works for a capped visitor.
        assert ask("How many students one?", "1.1.1.1").json()["cached"] is True
        assert ask("How many students four?", "2.2.2.2").status_code == 200
        assert ask("How many students five?", "3.3.3.3").status_code == 429  # global budget spent


def test_validation_and_generation_errors(cases_file, monkeypatch):
    class Broken(CountingGenerator):
        def _call(self, question, passages):
            raise GenerationError("Generation API failed (APIError).")

    client, _ = build(cases_file, monkeypatch, generator=Broken())
    with client:
        assert client.post("/api/ask", json={"question": "x"}).status_code == 422
        assert client.post("/api/ask", json={"question": "y" * 301}).status_code == 422
        long_words = " ".join(["word"] * 80)
        assert client.post("/api/search", json={"question": long_words}).status_code == 422
        failed = client.post("/api/ask", json={"question": "How many students?"})
        assert failed.status_code == 502 and "APIError" in failed.json()["detail"]


def test_without_api_key_search_works_and_ask_is_unavailable(cases_file, monkeypatch):
    client, _ = build(cases_file, monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY")
    with client:
        assert client.get("/api/info").json()["generation_enabled"] is False
        assert client.post("/api/search", json={"question": "How many students?"}).status_code == 200
        assert client.post("/api/ask", json={"question": "How many students?"}).status_code == 503


def test_startup_failure_keeps_liveness_and_reports_not_ready(cases_file):
    def broken(settings):
        raise RuntimeError("Could not load the embedding model.")

    with TestClient(create_app(Settings(cases_path=cases_file), atlas_factory=broken)) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 503 and "embedding model" in ready.json()["error"]
        assert client.post("/api/search", json={"question": "abc"}).status_code == 503


def test_daily_quota_resets_at_utc_midnight():
    now = [86400 * 100 + 10]
    quota = DailyQuota(1, clock=lambda: now[0])
    assert quota.take("a") and not quota.take("a")
    assert quota.seconds_until_reset() == 86400 - 10 + 1
    now[0] += 86400
    assert quota.take("a")


def test_answer_cache_evicts_least_recent():
    cache = AnswerCache(2)
    cache.put("A?", {"v": 1})
    cache.put("B", {"v": 2})
    cache.get("a")
    cache.put("C", {"v": 3})
    assert cache.get("B") is None and cache.get("A") == {"v": 1}


def test_visitor_id_hashes_and_respects_proxy_setting():
    class Req:
        client = type("C", (), {"host": "10.0.0.1"})()
        headers = {"x-forwarded-for": "203.0.113.9, 10.0.0.1"}

    behind = visitor_id(Req(), True)
    direct = visitor_id(Req(), False)
    assert behind != direct and len(behind) == 16 and "203" not in behind
    assert pubmed_url("12345678.txt") == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert pubmed_url("notes.txt") is None
