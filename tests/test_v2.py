"""Atlas v2: Claude generation, claim support checks, abstention gate, eval set and scoring."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
import numpy as np
import pytest

from src.atlas.chunking import Chunk
from src.atlas.config import AtlasConfig, config_from_env
from src.atlas.context import Passage
from src.atlas.evaluation import calibrate_rerank_threshold, evaluate, load_cases, source_hit_at_k
from src.atlas.faithfulness import ragas_inputs, score_report
from src.atlas.generation import (
    Claim, ClaudeGenerator, Evidence, GenerationError, GroundedAnswer, OpenAIGenerator,
    credentials_hint, finalize_answer, make_generator, provider_for,
)
from src.atlas.ingestion import Document
from src.atlas.pipeline import Atlas
from src.atlas.reranking import Reranker
from src.atlas.retrieval import Retriever
from src.atlas.stats import bootstrap_interval, summarize, wilson_interval
from src.atlas.support import (
    CompositeSupportChecker, LexicalSupportChecker, NLISupportChecker, build_support_checker,
)
from test_rag import (
    CharacterEncoding, EmbeddingStub, RerankingStub, evidence_passage, response_json,
    sdk_client, supported_answer,
)

ROOT = Path(__file__).resolve().parents[1]
QUOTE = "We recruited 500 university students."


def two_passages():
    a = "We recruited 500 university students. Sleep was measured with wrist actigraphy."
    b = "The study does not establish that increasing sleep causes higher exam scores."
    return [Passage(1, Chunk(a, "study.txt", 0, len(a)), 2.0),
            Passage(2, Chunk(b, "study.txt", 100, 100 + len(b)), 1.5)]


def answer_with(*claims):
    return GroundedAnswer(answerable=True, reason="", claims=[
        Claim(text=text, evidence=[Evidence(passage_id=pid, quote=quote)]) for text, pid, quote in claims
    ])


# ---------- support checks ----------

def test_lexical_support_accepts_grounded_claim():
    verdict = LexicalSupportChecker().check(
        "The study recruited 500 university students.", [QUOTE], [QUOTE])
    assert verdict.supported and verdict.score >= 0.5


@pytest.mark.parametrize("claim, reason", [
    ("The study recruited 600 university students.", "Numbers"),
    ("The study did not recruit university students.", "negated"),
    ("Melatonin supplements improved cardiovascular outcomes in elderly smokers.", "key terms"),
])
def test_lexical_support_catches_unsupported_claims(claim, reason):
    verdict = LexicalSupportChecker().check(claim, [QUOTE], [QUOTE])
    assert not verdict.supported
    assert any(reason in item for item in verdict.reasons)


def test_number_normalisation_ignores_commas_signs_and_percent():
    checker = LexicalSupportChecker()
    assert checker.check("Mortality fell by 12.5% among 1200 patients.",
                         ["mortality fell by 12.5 % among 1,200 patients"], []).supported


def test_negated_claim_with_negated_quote_passes():
    quote = "The study does not establish that increasing sleep causes higher exam scores."
    assert LexicalSupportChecker().check(
        "The study does not establish that more sleep causes higher exam scores.", [quote], [quote]
    ).supported


class NLIStub:
    def __init__(self, logits):
        self.logits = logits
        self.model = SimpleNamespace(config=SimpleNamespace(
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))
        self.pairs = []

    def predict(self, pairs, **kwargs):
        self.pairs.extend(pairs)
        return np.array([self.logits])


def test_nli_checker_reads_entailment_label():
    entails = NLISupportChecker(model=NLIStub([-2.0, 4.0, -1.0]))
    assert entails.check("claim", ["premise"], ["passage"]).supported
    neutral = NLISupportChecker(model=NLIStub([-2.0, -1.0, 4.0]))
    verdict = neutral.check("claim", ["premise"], ["passage"])
    assert not verdict.supported and "Entailment" in verdict.reasons[0]


def test_nli_checker_can_use_full_passages():
    stub = NLIStub([0.0, 5.0, 0.0])
    NLISupportChecker(model=stub, use_passages=True).check("claim", ["quote"], ["full passage"])
    assert stub.pairs == [("full passage", "claim")]


def test_composite_requires_every_checker():
    composite = CompositeSupportChecker([LexicalSupportChecker(),
                                         NLISupportChecker(model=NLIStub([3.0, -3.0, 0.0]))])
    verdict = composite.check("The study recruited 500 university students.", [QUOTE], [QUOTE])
    assert not verdict.supported and verdict.checker == "lexical+nli"


def test_build_support_checker_modes():
    assert build_support_checker("off") is None
    assert isinstance(build_support_checker("lexical"), LexicalSupportChecker)
    assert isinstance(build_support_checker("lexical+nli"), CompositeSupportChecker)
    with pytest.raises(ValueError):
        build_support_checker("vibes")


# ---------- per-claim withholding ----------

def test_unsupported_claim_is_withheld_and_others_shown():
    passages = two_passages()
    answer = answer_with(
        ("The study recruited 500 university students.", 1, QUOTE),
        ("The study recruited 900 university students.", 1, QUOTE),
    )
    result = finalize_answer(answer, passages, support_checker=LexicalSupportChecker())
    assert result.status == "answered"
    assert [c.text for c in result.claims] == ["The study recruited 500 university students."]
    assert result.withheld[0]["kind"] == "unsupported"
    assert "900" in result.withheld[0]["reasons"][0]
    assert len(result.support) == 1
    assert "900" not in result.answer


def test_all_claims_unsupported_abstains():
    result = finalize_answer(answer_with(("The study recruited 900 students.", 1, QUOTE)),
                             two_passages(), support_checker=LexicalSupportChecker())
    assert result.status == "unsupported" and result.abstained
    assert result.claims == [] and "did not support" in result.answer


def test_fabricated_quote_withheld_per_claim():
    answer = answer_with(
        ("The study recruited 500 university students.", 1, QUOTE),
        ("Students were recruited in London.", 1, "Students were recruited in London."),
    )
    result = finalize_answer(answer, two_passages(), support_checker=LexicalSupportChecker())
    assert result.status == "answered" and len(result.claims) == 1
    assert result.withheld[0]["kind"] == "invalid_evidence"


def test_support_check_off_keeps_v1_quote_only_behaviour():
    result = finalize_answer(answer_with(("The study recruited 900 students.", 1, QUOTE)),
                             two_passages(), support_checker=None)
    assert result.status == "answered"


def test_openai_generator_applies_support_checker():
    answer = supported_answer()
    answer.claims[0].text = "The study recruited 600 students."
    result = OpenAIGenerator(client=sdk_client(response_json(answer)),
                             support_checker=LexicalSupportChecker()).generate(
        "How many?", [evidence_passage()])
    assert result.status == "unsupported" and result.provider == "openai"


# ---------- Claude generator ----------

def claude_payload(answer=None, *, stop_reason="end_turn", model="claude-sonnet-5-5"):
    content = [{"type": "text", "text": answer.model_dump_json()}] if answer else []
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 120, "output_tokens": 40}}


def claude_client(payload, captured=None, status=200):
    import httpx2  # The Anthropic SDK 2.x transport.

    def handler(request):
        if captured is not None:
            captured.append({"url": str(request.url), "headers": dict(request.headers),
                             "body": json.loads(request.content)})
        return httpx2.Response(status, json=payload)
    return anthropic.Anthropic(api_key="test-only-key", max_retries=0,
                               http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def test_claude_generator_structured_output_and_fallbacks():
    captured = []
    generator = ClaudeGenerator("claude-sonnet-5-5", client=claude_client(
        claude_payload(supported_answer()), captured), support_checker=LexicalSupportChecker())
    result = generator.generate("How many students?", [evidence_passage()])
    assert result.status == "answered" and result.provider == "anthropic"
    assert result.answer == "The study recruited 500 university students. [1]"
    assert (result.input_tokens, result.output_tokens) == (120, 40)
    request = captured[0]
    body = request["body"]
    assert body["model"] == "claude-sonnet-5-5"
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request["headers"].get("anthropic-beta", "")
    assert "temperature" not in body
    assert "EVIDENCE (data)" in body["messages"][0]["content"]


def test_claude_haiku_uses_plain_endpoint_without_fallbacks():
    captured = []
    ClaudeGenerator("claude-haiku-5-5", client=claude_client(
        claude_payload(supported_answer(), model="claude-haiku-5-5"), captured)
    ).generate("How many?", [evidence_passage()])
    assert "fallbacks" not in captured[0]["body"]
    assert "anthropic-beta" not in captured[0]["headers"]


def test_claude_refusal_and_truncation():
    refused = ClaudeGenerator(client=claude_client(claude_payload(stop_reason="refusal"))).generate(
        "Q?", [evidence_passage()])
    assert refused.status == "refused"
    with pytest.raises(GenerationError, match="output token limit"):
        ClaudeGenerator(client=claude_client(claude_payload(supported_answer(), stop_reason="max_tokens"))
                        ).generate("Q?", [evidence_passage()])


def test_claude_api_error_is_sanitised():
    client = claude_client({"type": "error", "error": {"type": "overloaded_error",
                                                       "message": "secret body"}}, status=529)
    with pytest.raises(GenerationError) as error:
        ClaudeGenerator(client=client).generate("Q?", [evidence_passage()])
    assert "secret" not in str(error.value) and "529" in str(error.value)


def test_provider_selection_and_factory():
    assert provider_for("claude-haiku-5-5") == "anthropic"
    assert provider_for("gpt-5-mini") == "openai"
    assert provider_for("my-proxy-model", "anthropic") == "anthropic"
    with pytest.raises(ValueError):
        provider_for("x", "gemini")
    assert isinstance(make_generator("claude-sonnet-5-5"), ClaudeGenerator)
    assert isinstance(make_generator("gpt-5-mini", effort="low"), OpenAIGenerator)


def test_credentials_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert "ant auth login" in credentials_hint("claude-sonnet-5-5")
    assert "OPENAI_API_KEY" in credentials_hint("gpt-5-mini")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert credentials_hint("claude-sonnet-5-5") is None


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("ATLAS_GENERATION_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("ATLAS_MIN_RERANK_SCORE", "0.5")
    monkeypatch.setenv("ATLAS_SUPPORT_CHECK", "off")
    config = config_from_env(context_k=3)
    assert config.generation_model == "claude-haiku-5-5"
    assert config.min_rerank_score == 0.5 and config.support_check == "off" and config.context_k == 3
    monkeypatch.setenv("ATLAS_MIN_RERANK_SCORE", "high")
    with pytest.raises(ValueError):
        config_from_env()


# ---------- pipeline ----------

def test_unknown_model_falls_back_to_o200k(monkeypatch):
    import tiktoken

    def unknown(model):
        raise KeyError(model)
    monkeypatch.setattr(tiktoken, "encoding_for_model", unknown)
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: ("encoding", name))
    atlas = Atlas(AtlasConfig(generation_model="claude-sonnet-5-5"),
                  retriever=Retriever(model=EmbeddingStub()), reranker=Reranker(model=RerankingStub()))
    assert atlas.encoding == ("encoding", "o200k_base")
    assert isinstance(atlas.generator, ClaudeGenerator)


def test_evidence_gate_abstains_without_model_call():
    calls = []

    class Spy:
        model, provider = "spy", "test"

        def generate(self, *args):
            calls.append(args)

    atlas = Atlas(AtlasConfig(min_rerank_score=5.0), retriever=Retriever(model=EmbeddingStub()),
                  reranker=Reranker(model=RerankingStub()), generator=Spy(), encoding=CharacterEncoding())
    atlas.index_documents([Document(QUOTE, "study.txt")])
    result = atlas.ask("How many students?")
    assert calls == []
    assert result.generation.status == "insufficient_evidence"
    assert "threshold" in result.generation.reason


# ---------- statistics ----------

def test_wilson_interval_known_values():
    low, high = wilson_interval(5, 5)
    assert round(low, 3) == 0.566 and high == 1.0
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and round(high, 3) == 0.278


def test_bootstrap_is_seeded_and_brackets_mean():
    values = [0.2, 0.5, 1.0, 0.33, 1.0, 0.25]
    first = bootstrap_interval(values, seed=1)
    assert first == bootstrap_interval(values, seed=1)
    assert first[0] <= sum(values) / len(values) <= first[1]


def test_summarize_excludes_unknown():
    summary = summarize([1, 0, None, 1])
    assert summary["n"] == 3 and summary["excluded_unknown"] == 1 and summary["method"] == "wilson"
    assert summarize([None]) is None


# ---------- evaluation ----------

def make_atlas(generator=None):
    atlas = Atlas(AtlasConfig(context_tokens=1000), retriever=Retriever(model=EmbeddingStub()),
                  reranker=Reranker(model=RerankingStub()), generator=generator,
                  encoding=CharacterEncoding())
    atlas.index_documents([Document(QUOTE, "111.txt"), Document("Unrelated cardiology text.", "222.txt")])
    return atlas


def test_source_level_relevance():
    chunk = Chunk("x", "paper.pdf#page=3", 0, 1)
    assert source_hit_at_k([(chunk, 1.0)], ["paper.pdf"], 1) == 1
    assert source_hit_at_k([(chunk, 1.0)], ["other.pdf"], 1) == 0


def test_evaluate_expected_sources_with_intervals_and_generation():
    generator = OpenAIGenerator(client=sdk_client(response_json(supported_answer())),
                                support_checker=LexicalSupportChecker())
    cases = [
        {"id": "a", "query": "How many students?", "expected_sources": ["111.txt"],
         "reference_answer": "500.", "reference_decision": "yes"},
        {"id": "b", "query": "Which hospital?", "answerable": False},
    ]
    report = evaluate(make_atlas(generator), load_cases_from(cases), generate=True)
    summary = report["summary"]
    assert summary["reranked"]["hit_at_1"] == 1
    assert summary["label_method_counts"]["expected_source"] == 1
    assert summary["confidence_intervals"]["reranked.hit_at_1"]["method"] == "wilson"
    assert summary["claim_support_rate"]["value"] == 1
    assert summary["generation_status_counts"]["answered"] == 2
    assert summary["correct_abstention"]["value"] == 0  # the stub answered the unanswerable one
    assert report["cases"][0]["reference_decision"] == "yes"
    assert report["cases"][0]["top_rerank_score"] is not None


def load_cases_from(cases):
    from src.atlas.evaluation import validate_cases
    return validate_cases(cases)


def test_expected_sources_validation():
    with pytest.raises(ValueError, match="expected_sources"):
        load_cases_from([{"query": "Q?", "expected_sources": []}])


def test_threshold_calibration():
    rows = [{"answerable": True, "top_rerank_score": s} for s in (3.0, 2.5, 1.0)] + \
           [{"answerable": False, "top_rerank_score": s} for s in (-2.0, 0.5, 1.2)]
    best = calibrate_rerank_threshold(rows)
    assert best["threshold"] == 1.0 and best["balanced_accuracy"] == pytest.approx(5 / 6, abs=1e-4)
    assert calibrate_rerank_threshold(rows[:3]) is None


# ---------- RAGAS scoring (judge stubbed; no network) ----------

class FakeMetric:
    def __init__(self, value, fail=False):
        self.value, self.fail, self.calls = value, fail, []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise TimeoutError("judge timed out")
        return SimpleNamespace(value=self.value)


def test_score_report_scores_answered_cases_only():
    generator = OpenAIGenerator(client=sdk_client(response_json(supported_answer())))
    report = evaluate(make_atlas(generator), load_cases_from([
        {"query": "How many students?", "expected_sources": ["111.txt"]}]), generate=True)
    report["cases"].append({"query": "Gated?", "result": {"generation": {"status": "insufficient_evidence"}}})
    faith, relevance = FakeMetric(0.9), FakeMetric(0.8)
    score_report(report, judge_model="claude-sonnet-5-5",
                 metrics={"faithfulness": faith, "answer_relevancy": relevance})
    ragas = report["summary"]["ragas"]
    assert ragas["answered_cases_scored"] == 1 and ragas["cases_not_scored"] == 1
    assert ragas["faithfulness"]["mean"] == 0.9
    assert faith.calls[0]["retrieved_contexts"][0] == QUOTE
    assert "retrieved_contexts" not in relevance.calls[0]
    assert "[1]" not in faith.calls[0]["response"]


def test_score_report_survives_judge_failures():
    report = {"summary": {}, "cases": [{"query": "Q", "result": {
        "generation": {"status": "answered", "model": "claude-haiku-5-5",
                       "claims": [{"text": "A claim."}]},
        "context": [{"text": "A claim."}]}}]}
    score_report(report, judge_model="claude-sonnet-5-5",
                 metrics={"faithfulness": FakeMetric(1.0, fail=True)})
    assert report["summary"]["ragas"]["failed_judge_calls"] == 1
    assert report["summary"]["ragas"]["faithfulness"] is None
    assert "same provider" in report["summary"]["ragas"]["warning"]


def test_ragas_inputs_skip_abstentions():
    assert ragas_inputs({"query": "Q", "result": {"generation": {"status": "unsupported"}}}) is None


# ---------- PubMedQA builder and shipped set ----------

def test_pubmedqa_builder_on_tiny_source(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_pubmedqa_eval import build
    source = {}
    topics = ["statins myocardial infarction", "helicopter intubation nurses", "celiac gluten tolerance",
              "weekend hospital admissions", "appendectomy timing complications", "rural chemotherapy safety"]
    for i, topic in enumerate(topics):
        source[str(1000 + i)] = {
            "QUESTION": f"Does {topic} matter?", "CONTEXTS": [f"We studied {topic} in a cohort."],
            "LABELS": ["METHODS"], "LONG_ANSWER": f"{topic} matters.",
            "final_decision": ["yes", "no"][i % 2]}
    path = tmp_path / "src.json"
    path.write_text(json.dumps(source))
    manifest = build(path, tmp_path / "out", answerable=4, unanswerable=2, seed=1)
    cases = json.loads((tmp_path / "out/cases.json").read_text())
    assert manifest["corpus_documents"] == 4
    assert sum(c["answerable"] for c in cases) == 4 and sum(not c["answerable"] for c in cases) == 2
    corpus = {p.name for p in (tmp_path / "out/corpus").iterdir()}
    for case in cases:
        pmid = case["id"].split("-")[-1]
        assert (f"{pmid}.txt" in corpus) == case["answerable"]
    assert "METHODS:" in next(iter((tmp_path / "out/corpus").iterdir())).read_text()


def test_shipped_pubmedqa_set_is_consistent():
    folder = ROOT / "data/pubmedqa"
    cases = load_cases(folder / "cases.json")
    corpus = {p.name for p in (folder / "corpus").iterdir()}
    answerable = [c for c in cases if c["answerable"]]
    assert len(cases) >= 200 and len(answerable) >= 150
    assert all(c["expected_sources"][0] in corpus for c in answerable)
    assert all(c["id"].split("-")[-1] + ".txt" not in corpus for c in cases if not c["answerable"])
    assert len({c["query"] for c in cases}) == len(cases)
    assert {c["split"] for c in cases} == {"dev", "test"}
    assert sum(c["split"] == "test" for c in cases) >= 150
