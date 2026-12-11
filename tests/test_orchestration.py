"""Feature 3: stage tracing, experiment comparison, and the optional LangGraph pipeline.

Nothing here touches the network: LangSmith gets a mock client, and the models
are the same stubs the other tests use.
"""

from unittest import mock

import pytest

from src.atlas import tracing
from src.atlas.config import AtlasConfig
from src.atlas.experiments import (
    EVALUATORS, case_example, compare_reports, correct_abstention, ensure_dataset,
    false_abstention, format_comparison, gold_in_context, run_langsmith_experiment,
)
from src.atlas.generation import OpenAIGenerator
from src.atlas.ingestion import Document
from src.atlas.pipeline import Atlas
from src.atlas.retrieval import Retriever
from src.atlas.reranking import Reranker
from src.atlas.support import LexicalSupportChecker
from test_rag import CharacterEncoding, EmbeddingStub, RerankingStub, response_json, sdk_client, supported_answer

QUOTE = "We recruited 500 university students."


def make_atlas(**config):
    generator = OpenAIGenerator(client=sdk_client(response_json(supported_answer())),
                                support_checker=LexicalSupportChecker())
    atlas = Atlas(AtlasConfig(context_tokens=1000, **config), retriever=Retriever(model=EmbeddingStub()),
                  reranker=Reranker(model=RerankingStub()), generator=generator,
                  encoding=CharacterEncoding())
    atlas.index_documents([Document(QUOTE, "111.txt"), Document("Unrelated cardiology text.", "222.txt")])
    return atlas


def walk(run, depth=0):
    yield depth, run
    for child in run.child_runs:
        yield from walk(child, depth + 1)


# ---------- tracing ----------

def test_tracing_is_off_by_default(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    assert tracing.enabled() is False
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert tracing.enabled() is tracing.available()


def test_traced_is_identity_without_langsmith(monkeypatch):
    monkeypatch.setattr(tracing, "_traceable", None)

    def stage(x):
        return x + 1

    assert tracing.traced("stage")(stage) is stage
    monkeypatch.setattr(tracing, "_current_run", None)
    tracing.add_metadata(a=1)  # no error without a run


@pytest.mark.skipif(not tracing.available(), reason="langsmith not installed")
def test_ask_produces_one_trace_with_a_run_per_stage():
    from langsmith import Client
    from langsmith.run_helpers import tracing_context
    finished = []
    with tracing_context(enabled=True, client=mock.MagicMock(spec=Client)):
        make_atlas().ask("How many students?", langsmith_extra={"on_end": finished.append})
    root = finished[0]
    runs = {run.name: (depth, run) for depth, run in walk(root)}
    assert root.name == "atlas.ask"
    assert root.metadata["generation_model"] == "gpt-4.1-mini-2025-04-14"
    for stage in ("search", "retrieve", "rerank", "pack_context", "evidence_gate",
                  "generate_answer", "llm_call", "verify_claims"):
        assert stage in runs, stage
    assert runs["retrieve"][1].run_type == "retriever"
    assert runs["retrieve"][1].outputs["documents"][0]["metadata"]["source"] == "111.txt"
    llm = runs["llm_call"][1]
    assert llm.run_type == "llm"
    assert llm.outputs["usage_metadata"] == {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130}
    assert llm.metadata["ls_provider"] == "openai"
    assert runs["verify_claims"][1].outputs["status"] == "answered"
    # Stage nesting: retrieval sits under search, the LLM call under generation.
    assert runs["retrieve"][0] == runs["search"][0] + 1
    assert runs["llm_call"][0] == runs["generate_answer"][0] + 1
    assert root.outputs["status"] == "answered"


# ---------- experiments ----------

def stat(mean, low, high, n=50):
    return {"mean": mean, "ci95": [low, high], "n": n, "excluded_unknown": 0, "method": "wilson"}


def report(model, hit, abstain, tokens):
    return {"summary": {
        "cases": 50, "config": {"generation_model": model},
        "tokens": {"input_tokens": tokens, "output_tokens": tokens // 10},
        "mean_timings_ms": {"total": 1234.0},
        "confidence_intervals": {"reranked.hit_at_3": stat(*hit),
                                 "correct_abstention": stat(*abstain)},
    }}


def test_compare_reports_flags_overlapping_intervals():
    rows = compare_reports({"haiku": report("claude-haiku-5-5", (0.80, 0.70, 0.88), (0.2, 0.1, 0.35), 1000),
                            "sonnet": report("claude-sonnet-5-5", (0.82, 0.72, 0.90), (0.9, 0.75, 0.97), 1200)})
    by_metric = {row["metric"]: row for row in rows}
    assert by_metric["Retrieval hit@3 (reranked)"]["intervals_overlap"] is True
    assert by_metric["Correct abstention"]["intervals_overlap"] is False
    table = format_comparison(rows)
    assert "| Retrieval hit@3 (reranked) (higher better) | 0.800 [0.70, 0.88] n=50" in table
    assert "~ no (intervals overlap)" in table and "| yes |" in table
    assert "claude-sonnet-5-5" in table and "RAGAS" not in table


def test_case_example_and_evaluators():
    example = case_example({"id": "x", "query": "Q?", "answerable": True, "split": "dev",
                            "expected_sources": ["111.txt"], "reference_decision": "yes"})
    assert example["inputs"] == {"question": "Q?"}
    assert example["outputs"]["expected_sources"] == ["111.txt"]
    assert example["metadata"] == {"id": "x", "split": "dev"}
    answered = {"context": [{"source": "111.txt"}], "generation": {"status": "answered", "claims": [1], "withheld": []}}
    abstained = {"context": [{"source": "222.txt"}], "generation": {"status": "insufficient_evidence"}}
    gold = {"answerable": True, "expected_sources": ["111.txt"]}
    assert gold_in_context(answered, gold)["score"] == 1
    assert gold_in_context(abstained, gold)["score"] == 0
    assert false_abstention(abstained, gold)["score"] == 1
    assert correct_abstention(abstained, {"answerable": False})["score"] == 1
    assert correct_abstention(abstained, gold)["score"] is None


def test_langsmith_experiment_uploads_dataset_once_and_scores_cases():
    client = mock.MagicMock()
    client.has_dataset.return_value = False
    captured = {}

    def fake_evaluate(target, **kwargs):
        captured.update(kwargs)
        captured["output"] = target({"question": "How many students?"})
        return "experiment-results"

    cases = [{"id": "a", "query": "How many students?", "expected_sources": ["111.txt"], "split": "dev"}]
    atlas = make_atlas()
    result = run_langsmith_experiment(atlas, cases, dataset_name="atlas-test",
                                      experiment_prefix="gpt", client=client, evaluate_fn=fake_evaluate)
    assert result == "experiment-results"
    client.create_dataset.assert_called_once()
    assert client.create_examples.call_args.kwargs["examples"][0]["inputs"] == {"question": "How many students?"}
    assert captured["evaluators"] == EVALUATORS
    assert captured["metadata"]["support_check"] == "lexical"
    assert captured["output"]["generation"]["status"] == "answered"
    assert "dense" not in captured["output"]
    for evaluator in EVALUATORS:
        evaluator(captured["output"], case_example(cases[0])["outputs"])
    client.has_dataset.return_value = True
    ensure_dataset(client, "atlas-test", cases)
    client.create_dataset.assert_called_once()  # not created twice


# ---------- LangGraph ----------

import importlib.util

needs_langgraph = pytest.mark.skipif(importlib.util.find_spec("langgraph") is None,
                                     reason="langgraph not installed (requirements-graph.txt)")


@needs_langgraph
def test_graph_matches_plain_pipeline():
    from src.atlas.graph import ask_with_graph
    atlas = make_atlas()
    plain = atlas.ask("How many students?")
    graphed = ask_with_graph(atlas, "How many students?")
    assert graphed.generation.status == plain.generation.status == "answered"
    assert graphed.generation.answer == plain.generation.answer
    assert [p.chunk.source for p in graphed.passages] == [p.chunk.source for p in plain.passages]
    assert set(graphed.timings_ms) == {"retrieval", "reranking", "context", "generation", "total"}


@needs_langgraph
def test_graph_takes_abstain_branch_when_evidence_is_weak():
    from src.atlas.graph import ask_with_graph, build_graph
    calls = []

    class Spy:
        model, provider = "spy", "test"

        def generate(self, *args):
            calls.append(args)

    atlas = make_atlas(min_rerank_score=5.0)
    atlas.generator = Spy()
    result = ask_with_graph(atlas, "How many students?")
    assert calls == []
    assert result.generation.status == "insufficient_evidence"
    nodes = set(build_graph(atlas).get_graph().nodes)
    assert {"retrieve", "rerank", "pack_context", "evidence_gate", "generate", "abstain"} <= nodes


@needs_langgraph
def test_graph_rejects_overlong_question():
    from src.atlas.graph import ask_with_graph
    with pytest.raises(ValueError):
        ask_with_graph(make_atlas(), " ".join(["word"] * 100))
