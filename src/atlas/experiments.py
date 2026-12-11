"""Compare evaluation runs side by side, locally or as LangSmith experiments.

Two ways to compare configurations (model, support check, evidence threshold):

1. **Local, free, offline.** Save each run with ``atlas evaluate --output a.json``
   and compare with ``atlas compare a.json b.json``. Prints one table with every
   headline metric and its 95% interval, so you can see whether a difference is
   bigger than the noise.

2. **LangSmith experiments.** ``atlas experiment --split dev --prefix sonnet``
   uploads the cases once as a LangSmith dataset, then runs Atlas over it.
   Every case becomes a trace you can open, and LangSmith's comparison view
   lines experiments up case by case. Needs ``LANGSMITH_API_KEY``.
"""

from __future__ import annotations

import json
from pathlib import Path

# (label, path into report["summary"], higher_is_better)
METRICS = [
    ("Retrieval hit@3 (reranked)", ("confidence_intervals", "reranked.hit_at_3"), True),
    ("Retrieval MRR (reranked)", ("confidence_intervals", "reranked.reciprocal_rank"), True),
    ("Gold doc in context", ("confidence_intervals", "context_hit_rate"), True),
    ("Correct abstention", ("confidence_intervals", "correct_abstention"), True),
    ("False abstention", ("confidence_intervals", "false_abstention"), False),
    ("Claim support rate", ("confidence_intervals", "claim_support_rate"), True),
    ("RAGAS faithfulness", ("ragas", "faithfulness"), True),
    ("RAGAS answer relevancy", ("ragas", "answer_relevancy"), True),
]


def _lookup(summary: dict, path) -> dict | None:
    value = summary
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value if isinstance(value, dict) and "mean" in value else None


def _cell(stat: dict | None) -> str:
    if not stat:
        return "n/a"
    low, high = stat["ci95"]
    return f"{stat['mean']:.3f} [{low:.2f}, {high:.2f}] n={stat['n']}"


def _overlap(a: dict | None, b: dict | None) -> bool:
    return bool(a and b) and a["ci95"][0] <= b["ci95"][1] and b["ci95"][0] <= a["ci95"][1]


def compare_reports(reports: dict[str, dict]) -> list[dict]:
    """One row per metric: each run's stat, plus whether the runs' intervals overlap."""
    rows = []
    for label, path, higher in METRICS:
        stats = {name: _lookup(report["summary"], path) for name, report in reports.items()}
        if not any(stats.values()):
            continue
        known = [s for s in stats.values() if s]
        overlapping = all(_overlap(a, b) for i, a in enumerate(known) for b in known[i + 1:])
        rows.append({"metric": label, "higher_is_better": higher, "runs": stats,
                     "intervals_overlap": overlapping})
    extras = {}
    for name, report in reports.items():
        summary = report["summary"]
        tokens = summary.get("tokens") or {}
        extras[name] = {
            "cases": summary.get("cases"),
            "model": (summary.get("config") or {}).get("generation_model"),
            "tokens_in": tokens.get("input_tokens"), "tokens_out": tokens.get("output_tokens"),
            "mean_total_ms": (summary.get("mean_timings_ms") or {}).get("total"),
        }
    rows.append({"metric": "_run_info", "runs": extras})
    return rows


def format_comparison(rows: list[dict]) -> str:
    """Markdown table. A '~' flag means the 95% intervals overlap: not a clear difference."""
    info = next(row for row in rows if row["metric"] == "_run_info")["runs"]
    names = list(info)
    lines = ["| Metric | " + " | ".join(names) + " | Clear difference? |",
             "| --- | " + " | ".join("---" for _ in names) + " | --- |"]
    for row in rows:
        if row["metric"] == "_run_info":
            continue
        arrow = "higher better" if row["higher_is_better"] else "lower better"
        verdict = "~ no (intervals overlap)" if row["intervals_overlap"] else "yes"
        lines.append(f"| {row['metric']} ({arrow}) | "
                     + " | ".join(_cell(row["runs"][n]) for n in names) + f" | {verdict} |")
    for key, label in (("model", "Model"), ("cases", "Cases"), ("tokens_in", "Input tokens"),
                       ("tokens_out", "Output tokens"), ("mean_total_ms", "Mean latency ms")):
        values = []
        for name in names:
            value = info[name].get(key)
            values.append(f"{value:.0f}" if isinstance(value, float) else str(value if value is not None else "n/a"))
        lines.append(f"| {label} | " + " | ".join(values) + " | |")
    return "\n".join(lines)


def load_report(path: str | Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if "summary" not in report:
        raise ValueError(f"{path} is not an `atlas evaluate --output` report.")
    return report


# --- LangSmith experiments ----------------------------------------------------------

def case_example(case: dict) -> dict:
    """A LangSmith dataset example for one evaluation case."""
    outputs = {"answerable": case.get("answerable", True)}
    for key in ("expected_sources", "reference_answer", "reference_decision"):
        if key in case:
            outputs[key] = case[key]
    metadata = {key: case[key] for key in ("id", "split", "dataset") if key in case}
    return {"inputs": {"question": case["query"]}, "outputs": outputs, "metadata": metadata}


def ensure_dataset(client, name: str, cases: list[dict], *, description: str = "") -> str:
    """Create the dataset once; later runs reuse it so experiments stay comparable."""
    if client.has_dataset(dataset_name=name):
        return name
    client.create_dataset(dataset_name=name, description=description)
    client.create_examples(dataset_name=name, examples=[case_example(c) for c in cases])
    return name


def _sources(outputs: dict) -> list[str]:
    return [item["source"].split("#", 1)[0] for item in outputs.get("context", [])]


# Evaluators use LangSmith's (outputs, reference_outputs) signature. Each returns
# a score (or None to skip) so LangSmith can average it per experiment.

def gold_in_context(outputs: dict, reference_outputs: dict) -> dict:
    gold = set(reference_outputs.get("expected_sources") or [])
    if not reference_outputs.get("answerable", True) or not gold:
        return {"key": "gold_in_context", "score": None}
    return {"key": "gold_in_context", "score": int(bool(gold & set(_sources(outputs))))}


def _abstained(outputs: dict) -> bool:
    status = (outputs.get("generation") or {}).get("status")
    return status in {"insufficient_evidence", "invalid_evidence", "unsupported"}


def correct_abstention(outputs: dict, reference_outputs: dict) -> dict:
    if reference_outputs.get("answerable", True):
        return {"key": "correct_abstention", "score": None}
    return {"key": "correct_abstention", "score": int(_abstained(outputs))}


def false_abstention(outputs: dict, reference_outputs: dict) -> dict:
    if not reference_outputs.get("answerable", True):
        return {"key": "false_abstention", "score": None}
    return {"key": "false_abstention", "score": int(_abstained(outputs))}


def claim_support_rate(outputs: dict, reference_outputs: dict) -> dict:
    generation = outputs.get("generation") or {}
    produced = len(generation.get("claims", [])) + len(generation.get("withheld", []))
    return {"key": "claim_support_rate",
            "score": len(generation.get("claims", [])) / produced if produced else None}


EVALUATORS = [gold_in_context, correct_abstention, false_abstention, claim_support_rate]


def run_langsmith_experiment(atlas, cases: list[dict], *, dataset_name: str,
                             experiment_prefix: str, client=None, evaluate_fn=None,
                             max_concurrency: int = 2):
    """Run Atlas over a LangSmith dataset and score each case.

    ``client`` and ``evaluate_fn`` are injectable so tests run without a network.
    """
    if client is None:
        from langsmith import Client
        client = Client()
    if evaluate_fn is None:
        from langsmith import evaluate as evaluate_fn
    ensure_dataset(client, dataset_name, cases,
                   description="Atlas evaluation cases (see data/pubmedqa/MANIFEST.json).")

    def target(inputs: dict) -> dict:
        result = atlas.ask(inputs["question"]).to_dict()
        # Keep the trace readable: drop the 20 dense/reranked candidates.
        return {key: result[key] for key in ("question", "generation", "context", "timings_ms")}

    return evaluate_fn(
        target, data=dataset_name, evaluators=EVALUATORS, client=client,
        experiment_prefix=experiment_prefix, metadata=atlas.trace_metadata(),
        max_concurrency=max_concurrency,
    )
