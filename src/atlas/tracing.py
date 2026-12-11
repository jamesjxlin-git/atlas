"""Optional LangSmith tracing for each pipeline stage.

Atlas runs the same with or without LangSmith. When the ``langsmith`` package is
missing, every decorator here returns the function unchanged. When it is
installed, a stage only sends data if tracing is switched on with the standard
environment variables:

    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=atlas-dev        # optional; defaults to "default"

So tests, the CLI and the Streamlit app pay nothing unless you opt in.

Each stage gets a LangSmith ``run_type`` so the UI renders it well:
``retriever`` runs show their documents, ``llm`` runs show token use and cost,
and ``chain`` runs group the steps beneath them.
"""

from __future__ import annotations

import os
from typing import Any, Callable

try:  # pragma: no cover - exercised implicitly by whichever branch is installed
    from langsmith import traceable as _traceable
    from langsmith.run_helpers import get_current_run_tree as _current_run
except ImportError:  # LangSmith is optional
    _traceable = None
    _current_run = None


def available() -> bool:
    """True when the langsmith package is importable."""
    return _traceable is not None


def enabled() -> bool:
    """True when traces will actually be sent (package present and switched on)."""
    flag = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2") or ""
    return available() and flag.strip().lower() in {"1", "true", "yes"}


def traced(name: str, *, run_type: str = "chain",
           process_inputs: Callable[[dict], dict] | None = None,
           process_outputs: Callable[[Any], dict] | None = None,
           metadata: dict | None = None):
    """Decorate a stage as a LangSmith run, or do nothing without LangSmith.

    ``process_inputs`` / ``process_outputs`` shrink what gets uploaded. Pipeline
    objects hold model handles and whole chunk lists, so each stage sends a
    small, readable summary instead of the raw Python objects.
    """
    def decorate(function):
        if _traceable is None:
            return function
        kwargs = {"name": name, "run_type": run_type}
        if process_inputs is not None:
            kwargs["process_inputs"] = process_inputs
        if process_outputs is not None:
            kwargs["process_outputs"] = process_outputs
        if metadata:
            kwargs["metadata"] = metadata
        return _traceable(**kwargs)(function)
    return decorate


def add_metadata(**values):
    """Attach key/value metadata to the run that is currently open, if any."""
    if _current_run is None:
        return
    run = _current_run()
    if run is not None:
        run.add_metadata({key: value for key, value in values.items() if value is not None})


# --- Small serialisers shared by the pipeline stages -------------------------------

def chunk_documents(items) -> dict:
    """LangSmith renders retriever outputs shaped as {"documents": [...]}."""
    return {"documents": [
        {"page_content": chunk.text,
         "metadata": {"source": chunk.source, "start": chunk.start, "end": chunk.end,
                      "score": round(float(score), 4)}}
        for chunk, score in items
    ]}


def passage_documents(passages) -> dict:
    return {"documents": [
        {"page_content": p.chunk.text,
         "metadata": {"passage_id": p.id, "source": p.chunk.source,
                      "rerank_score": round(float(p.score), 4)}}
        for p in passages
    ]}


def drop_self(inputs: dict) -> dict:
    """Remove ``self`` (and other heavy objects) from a method's traced inputs."""
    cleaned = {}
    for key, value in inputs.items():
        if key == "self":
            continue
        if key in {"results", "dense"} and isinstance(value, list):
            cleaned[key] = f"{len(value)} candidates"
        elif key == "passages" and isinstance(value, list):
            cleaned[key] = [{"id": p.id, "source": p.chunk.source} for p in value]
        elif key == "result" and hasattr(value, "question"):
            cleaned["question"] = value.question
        else:
            cleaned[key] = value
    return cleaned
