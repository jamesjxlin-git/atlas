"""Optional LangGraph version of the Atlas pipeline.

The plain ``Atlas.ask`` method already runs the same steps in order and is what
the API uses. This module expresses that pipeline as a LangGraph state graph:

    retrieve -> rerank -> pack_context -> evidence_gate --(enough evidence)--> generate -> END
                                                       \\--(too weak)--------> abstain  -> END

Why keep both? The pipeline is a straight line with one branch, so a graph
framework adds little today. The graph earns its place once Atlas grows loops
or more branches, for example "retrieve again with a rewritten query when the
gate fails" or "ask a second model when claims are withheld". Those are a new
node and an edge here, rather than nested if-statements in ``pipeline.py``.

Install with ``pip install -r requirements-graph.txt``. Every node reuses the
traced methods on ``Atlas``, so LangSmith shows the same stage runs either way.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, TypedDict

from .generation import GenerationResult
from .pipeline import Atlas, SearchResult


class AtlasState(TypedDict, total=False):
    question: str
    dense: list
    reranked: list
    passages: list
    gate_reason: str | None
    generation: GenerationResult
    timings_ms: dict[str, float]


def _timed(state: AtlasState, stage: str, start: float) -> dict[str, float]:
    timings = dict(state.get("timings_ms") or {})
    timings[stage] = (perf_counter() - start) * 1000
    return timings


def build_graph(atlas: Atlas):
    """Compile the Atlas state graph. Raises ImportError without langgraph."""
    from langgraph.graph import END, START, StateGraph

    def retrieve(state: AtlasState) -> dict[str, Any]:
        start = perf_counter()
        # search() validates the question length; reuse its checks via the retriever stage.
        dense = atlas._retrieve(state["question"])
        return {"dense": dense, "timings_ms": _timed(state, "retrieval", start)}

    def rerank(state: AtlasState) -> dict[str, Any]:
        start = perf_counter()
        reranked = atlas._rerank(state["question"], state["dense"])
        return {"reranked": reranked, "timings_ms": _timed(state, "reranking", start)}

    def pack(state: AtlasState) -> dict[str, Any]:
        start = perf_counter()
        return {"passages": atlas._pack(state["reranked"]),
                "timings_ms": _timed(state, "context", start)}

    def gate(state: AtlasState) -> dict[str, Any]:
        probe = SearchResult(state["question"], state["dense"], state["reranked"],
                             state["passages"], {})
        return {"gate_reason": atlas.evidence_gate(probe)}

    def generate(state: AtlasState) -> dict[str, Any]:
        start = perf_counter()
        generation = atlas.generator.generate(state["question"], state["passages"])
        return {"generation": generation, "timings_ms": _timed(state, "generation", start)}

    def abstain(state: AtlasState) -> dict[str, Any]:
        return {"generation": GenerationResult(
            status="insufficient_evidence", reason=state["gate_reason"],
            model=getattr(atlas.generator, "model", ""),
            provider=getattr(atlas.generator, "provider", ""),
        )}

    def route(state: AtlasState) -> str:
        return "abstain" if state.get("gate_reason") else "generate"

    graph = StateGraph(AtlasState)
    for name, node in (("retrieve", retrieve), ("rerank", rerank), ("pack_context", pack),
                       ("evidence_gate", gate), ("generate", generate), ("abstain", abstain)):
        graph.add_node(name, node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "pack_context")
    graph.add_edge("pack_context", "evidence_gate")
    graph.add_conditional_edges("evidence_gate", route, {"generate": "generate", "abstain": "abstain"})
    graph.add_edge("generate", END)
    graph.add_edge("abstain", END)
    return graph.compile()


def ask_with_graph(atlas: Atlas, question: str, *, graph=None) -> SearchResult:
    """Same contract as ``Atlas.ask``: returns a SearchResult with ``generation`` set."""
    tokenizer = atlas.retriever.model.tokenizer
    limit = min(64, atlas.retriever.model.max_seq_length
                - tokenizer.num_special_tokens_to_add(pair=False))
    if not question.strip() or len(tokenizer.encode(question, add_special_tokens=False)) > limit:
        raise ValueError(f"Use a nonempty question of at most {limit} embedding tokens.")
    graph = graph or build_graph(atlas)
    state = graph.invoke({"question": question, "timings_ms": {}},
                         config={"run_name": "atlas.graph", "metadata": atlas.trace_metadata()})
    timings = dict(state.get("timings_ms") or {})
    timings["total"] = sum(timings.values())
    return SearchResult(question, state["dense"], state["reranked"], state["passages"],
                        timings, generation=state["generation"])
