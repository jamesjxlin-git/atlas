"""Score generated answers with RAGAS faithfulness and answer relevancy.

This is the measured half of feature 1. ``evaluate(..., generate=True)``
produces answers; ``score_report`` adds per-case RAGAS scores and a summary
with 95% intervals to that report.

* Faithfulness: share of the answer's statements that the retrieved passages
  support, as judged by an LLM.
* Answer relevancy: how well the answer addresses the question, from questions
  the judge regenerates from the answer and compares by embedding similarity.

Only answered cases are scored. Abstentions have no answer to judge; they are
covered by the abstention metrics in ``evaluation.evaluate``.

The judge should differ from the generator, ideally a different model family,
to limit self-preference. ``ragas`` is an optional dependency
(``pip install -r requirements-eval.txt``); judge calls are billed.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from .generation import provider_for
from .stats import summarize

DEFAULT_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"


def ragas_inputs(row: dict) -> dict | None:
    """The question, answer text and contexts RAGAS needs, or None if not answered."""
    generation = (row.get("result") or {}).get("generation")
    if not generation or generation.get("status") != "answered":
        return None
    response = " ".join(claim["text"].strip() for claim in generation["claims"])
    contexts = [passage["text"] for passage in row["result"]["context"]]
    if not response or not contexts:
        return None
    return {"user_input": row["query"], "response": response, "retrieved_contexts": contexts}


def build_ragas_metrics(judge_model: str, *, judge_provider: str | None = None,
                        embedding_model: str = DEFAULT_EMBEDDINGS, max_tokens: int = 8000):
    import os
    # RAGAS sends usage telemetry by default; evaluation questions stay local.
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    try:
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness
    except ImportError:
        raise RuntimeError("RAGAS scoring needs `pip install -r requirements-eval.txt`.") from None
    provider = provider_for(judge_model, judge_provider)
    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        client = AsyncAnthropic()
    else:
        from openai import AsyncOpenAI
        client = AsyncOpenAI()
    llm = llm_factory(judge_model, provider=provider, client=client, max_tokens=max_tokens)
    embeddings = HuggingFaceEmbeddings(model=embedding_model)
    return {"faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings)}


async def _score_rows(rows, metrics, concurrency):
    semaphore = asyncio.Semaphore(concurrency)

    async def score(row):
        inputs = ragas_inputs(row)
        if inputs is None:
            return None
        scores = {}
        async with semaphore:
            for name, metric in metrics.items():
                arguments = inputs if name == "faithfulness" else {
                    "user_input": inputs["user_input"], "response": inputs["response"]}
                try:
                    result = await metric.ascore(**arguments)
                    scores[name] = float(result.value) if result.value is not None else None
                except Exception as error:  # A failed judge call must not sink the run.
                    scores[name] = None
                    scores.setdefault("errors", []).append(f"{name}: {type(error).__name__}")
        return scores

    return await asyncio.gather(*(score(row) for row in rows))


def score_report(report: dict, *, judge_model: str, judge_provider: str | None = None,
                 metrics: dict[str, Any] | None = None, concurrency: int = 4,
                 runner: Callable = asyncio.run) -> dict:
    """Add ``row["ragas"]`` to each answered case and ``summary["ragas"]`` to the report."""
    rows = report["cases"]
    metrics = metrics or build_ragas_metrics(judge_model, judge_provider=judge_provider)
    results = runner(_score_rows(rows, metrics, concurrency))
    for row, scores in zip(rows, results):
        row["ragas"] = scores
    scored = [scores for scores in results if scores is not None]
    summary = {"judge_model": judge_model, "answered_cases_scored": len(scored),
               "cases_not_scored": len(rows) - len(scored)}
    for name in metrics:
        values = [scores.get(name) for scores in scored]
        summary[name] = summarize(values)
    summary["failed_judge_calls"] = sum(len(scores.get("errors", [])) for scores in scored)
    generator_model = next((row["result"]["generation"]["model"] for row in rows
                            if (row.get("result") or {}).get("generation")), "")
    if generator_model and provider_for(generator_model) == provider_for(judge_model):
        summary["warning"] = ("The judge and generator come from the same provider; "
                              "consider a cross-provider judge to limit self-preference.")
    report["summary"]["ragas"] = summary
    return report
