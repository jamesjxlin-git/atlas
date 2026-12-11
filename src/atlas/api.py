"""FastAPI service for the public Atlas demo.

The demo answers questions over one fixed, open-access collection (the
PubMedQA abstracts in ``data/pubmedqa/corpus``) that is indexed once when the
process starts. With the image built by the Dockerfile, the model weights and
the embedding index are already inside the image, so start-up only loads them.

Endpoints:

* ``GET /``            the one-page demo UI (static HTML, no build step)
* ``GET /healthz``     liveness: the process is up
* ``GET /readyz``      readiness: the index is loaded and questions can be served
* ``GET /api/info``    corpus size, model, limits, sample questions
* ``POST /api/search`` retrieval only (no language model, no cost)
* ``POST /api/ask``    a grounded, cited answer (calls the language model)

Spend control, in the order a request meets them: a cached answer is returned
for a repeated question without counting against any limit; then a per-visitor
daily cap; then a global daily cap across all visitors. Limits live in process
memory, which is right for the single replica the demo runs on (see
docs/V2_FEATURES_3_4.md for when that stops being true).

Run locally: ``uvicorn src.atlas.api:app --port 8000``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import tracing
from .config import config_from_env
from .generation import GenerationError, credentials_hint

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger("atlas.api")

DISCLAIMER = ("Atlas shows evidence from research abstracts. It is not medical advice. "
              "Questions are logged to improve answer quality; do not enter personal or patient data.")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be a whole number.") from None


@dataclass
class Settings:
    corpus_dir: Path = ROOT / "data/pubmedqa/corpus"
    cases_path: Path = ROOT / "data/pubmedqa/cases.json"
    cache_dir: Path = ROOT / ".cache/embeddings"
    asks_per_visitor: int = 20       # per visitor per UTC day
    asks_per_day: int = 500          # all visitors together, per UTC day
    searches_per_visitor: int = 200  # retrieval is cheap but still uses CPU
    answer_cache_size: int = 512
    trust_proxy: bool = True         # behind Azure / Kubernetes ingress, use X-Forwarded-For
    max_question_chars: int = 300

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            corpus_dir=Path(os.getenv("ATLAS_CORPUS_DIR", defaults.corpus_dir)),
            cases_path=Path(os.getenv("ATLAS_CASES_PATH", defaults.cases_path)),
            cache_dir=Path(os.getenv("ATLAS_CACHE_DIR", defaults.cache_dir)),
            asks_per_visitor=_env_int("ATLAS_ASKS_PER_VISITOR", defaults.asks_per_visitor),
            asks_per_day=_env_int("ATLAS_ASKS_PER_DAY", defaults.asks_per_day),
            searches_per_visitor=_env_int("ATLAS_SEARCHES_PER_VISITOR", defaults.searches_per_visitor),
            answer_cache_size=_env_int("ATLAS_ANSWER_CACHE_SIZE", defaults.answer_cache_size),
            trust_proxy=os.getenv("ATLAS_TRUST_PROXY", "1") not in {"0", "false", "False"},
        )


class DailyQuota:
    """Fixed-window counters that reset at 00:00 UTC. Thread-safe, in memory."""

    def __init__(self, limit: int, *, clock: Callable[[], float] = time.time):
        self.limit = limit
        self.clock = clock
        self._day = None
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), tz=timezone.utc).strftime("%Y-%m-%d")

    def take(self, key: str) -> bool:
        with self._lock:
            today = self._today()
            if today != self._day:
                self._day, self._counts = today, {}
            used = self._counts.get(key, 0)
            if used >= self.limit:
                return False
            self._counts[key] = used + 1
            return True

    def remaining(self, key: str) -> int:
        with self._lock:
            if self._today() != self._day:
                return self.limit
            return max(0, self.limit - self._counts.get(key, 0))

    def seconds_until_reset(self) -> int:
        now = self.clock()
        return int(86400 - (now % 86400)) + 1


class AnswerCache:
    """Least-recently-used cache of finished answers, keyed by normalised question."""

    def __init__(self, size: int):
        self.size = size
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(question: str) -> str:
        return " ".join(question.casefold().split()).rstrip("?").strip()

    def get(self, question: str) -> dict | None:
        with self._lock:
            key = self.key(question)
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return self._items[key]

    def put(self, question: str, payload: dict):
        if self.size <= 0:
            return
        with self._lock:
            self._items[self.key(question)] = payload
            self._items.move_to_end(self.key(question))
            while len(self._items) > self.size:
                self._items.popitem(last=False)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


@dataclass
class ServiceState:
    settings: Settings
    atlas: object = None
    ready: bool = False
    error: str | None = None
    documents: int = 0
    generation_enabled: bool = False
    samples: list[str] = field(default_factory=list)
    model_lock: threading.Lock = field(default_factory=threading.Lock)


def pubmed_url(source: str) -> str | None:
    stem = Path(source.split("#", 1)[0]).stem
    return f"https://pubmed.ncbi.nlm.nih.gov/{stem}/" if stem.isdigit() else None


def passages_payload(result) -> list[dict]:
    return [{"id": p.id, "source": p.chunk.source, "url": pubmed_url(p.chunk.source),
             "text": p.chunk.text, "rerank_score": round(p.score, 3)}
            for p in result.passages]


def answer_payload(result) -> dict:
    generation = result.generation
    by_id = {p.id: p for p in result.passages}
    claims = []
    for claim in generation.claims:
        citations = []
        for item in claim.evidence:
            passage = by_id.get(item.passage_id)
            citations.append({"passage_id": item.passage_id, "quote": item.quote,
                              "source": passage.chunk.source if passage else None,
                              "url": pubmed_url(passage.chunk.source) if passage else None})
        claims.append({"text": claim.text, "citations": citations})
    return {
        "question": result.question, "status": generation.status, "answer": generation.answer,
        "reason": generation.reason, "claims": claims, "withheld": generation.withheld,
        "passages": passages_payload(result), "model": generation.model,
        "usage": {"input_tokens": generation.input_tokens,
                  "output_tokens": generation.output_tokens},
        "timings_ms": {key: round(value, 1) for key, value in result.timings_ms.items()},
    }


def sample_questions(path: Path, count: int = 6) -> list[str]:
    try:
        cases = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    # Dev-split answerable questions: safe to show (test cases stay unseen).
    picks = [c["query"] for c in cases if c.get("split") == "dev" and c.get("answerable", True)]
    return picks[:count]


def default_atlas_factory(settings: Settings):
    from .pipeline import Atlas
    from .ingestion import load_documents
    atlas = Atlas(config_from_env(), cache_dir=settings.cache_dir)
    documents = load_documents(settings.corpus_dir)
    atlas.index_documents(documents)
    return atlas, len(documents)


def visitor_id(request: Request, trust_proxy: bool) -> str:
    """A salted hash of the client address. The raw IP is never stored or traced."""
    address = request.client.host if request.client else "unknown"
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded.strip():
            address = forwarded.split(",")[0].strip()
    salt = os.getenv("ATLAS_VISITOR_SALT", "atlas-demo")
    return hashlib.sha256(f"{salt}:{address}".encode()).hexdigest()[:16]


def create_app(settings: Settings | None = None, *, atlas_factory=None,
               clock: Callable[[], float] = time.time) -> FastAPI:
    settings = settings or Settings.from_env()
    factory = atlas_factory or default_atlas_factory
    state = ServiceState(settings=settings)
    visitor_asks = DailyQuota(settings.asks_per_visitor, clock=clock)
    global_asks = DailyQuota(settings.asks_per_day, clock=clock)
    visitor_searches = DailyQuota(settings.searches_per_visitor, clock=clock)
    cache = AnswerCache(settings.answer_cache_size)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        try:
            state.atlas, state.documents = factory(settings)
            config = state.atlas.config
            state.generation_enabled = credentials_hint(
                config.generation_model, config.generation_provider or None) is None
            state.samples = sample_questions(settings.cases_path)
            state.ready = True
            log.info("Atlas ready: %d documents in %.1fs; generation %s; tracing %s",
                     state.documents, time.perf_counter() - started,
                     "on" if state.generation_enabled else "off (no API key)",
                     "on" if tracing.enabled() else "off")
        except Exception as error:  # keep serving /healthz so the failure is visible
            state.error = f"{type(error).__name__}: {error}"
            log.exception("Atlas failed to start")
        yield

    app = FastAPI(title="Atlas demo", version="2.0", lifespan=lifespan,
                  description="Grounded, cited answers over a fixed open-access collection.")
    app.state.atlas_service = state

    def require_ready():
        if not state.ready:
            raise HTTPException(503, detail=state.error or "Atlas is still loading.")

    def limited(quota: DailyQuota, key: str, message: str):
        if not quota.take(key):
            raise HTTPException(429, detail=message,
                                headers={"Retry-After": str(quota.seconds_until_reset())})

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if not state.ready:
            return JSONResponse({"ready": False, "error": state.error}, status_code=503)
        return {"ready": True}

    @app.get("/api/info")
    def info(request: Request):
        require_ready()
        config = state.atlas.config
        visitor = visitor_id(request, settings.trust_proxy)
        return {
            "documents": state.documents, "chunks": len(state.atlas.retriever.chunks),
            "collection": "PubMedQA PQA-L abstracts (MIT licence), conclusions removed",
            "generation_model": config.generation_model,
            "generation_enabled": state.generation_enabled,
            "support_check": config.support_check,
            "asks_remaining_today": min(visitor_asks.remaining(visitor),
                                        global_asks.remaining("all")),
            "sample_questions": state.samples, "disclaimer": DISCLAIMER,
        }

    @app.post("/api/search")
    def search(body: Question, request: Request):
        require_ready()
        visitor = visitor_id(request, settings.trust_proxy)
        limited(visitor_searches, visitor, "Daily search limit reached for this visitor.")
        try:
            with state.model_lock:
                result = state.atlas.search(body.question)
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from None
        return {"question": body.question, "passages": passages_payload(result),
                "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()}}

    @tracing.traced("api.ask", process_inputs=lambda inputs: {"question": inputs["question"]},
                    process_outputs=lambda payload: {"status": payload["status"],
                                                     "answer": payload["answer"]})
    def answer(question: str, visitor: str) -> dict:
        tracing.add_metadata(visitor=visitor, **state.atlas.trace_metadata())
        # The embedding and reranking models share one CPU and are not built for
        # concurrent calls, so only one search runs at a time. The language-model
        # call is network-bound and runs outside the lock.
        with state.model_lock:
            result = state.atlas.search(question)
        state.atlas.generate(result)
        return answer_payload(result)

    @app.post("/api/ask")
    def ask(body: Question, request: Request):
        require_ready()
        cached = cache.get(body.question)
        if cached is not None:
            return {**cached, "cached": True}
        if not state.generation_enabled:
            raise HTTPException(503, detail="Answer generation is not configured on this server. "
                                            "Retrieval (/api/search) still works.")
        visitor = visitor_id(request, settings.trust_proxy)
        limited(visitor_asks, visitor,
                f"You have used today's {settings.asks_per_visitor} questions. Try again tomorrow (UTC).")
        limited(global_asks, "all", "The demo reached today's question budget. Try again tomorrow (UTC).")
        try:
            payload = answer(body.question, visitor)
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from None
        except GenerationError as error:
            raise HTTPException(502, detail=str(error)) from None
        # Only cache stable outcomes; a refusal or error is worth retrying later.
        if payload["status"] in {"answered", "insufficient_evidence", "unsupported"}:
            cache.put(body.question, payload)
        return {**payload, "cached": False}

    return app


def _lazy_app():
    logging.basicConfig(level=os.getenv("ATLAS_LOG_LEVEL", "INFO"))
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    return create_app()


# `uvicorn src.atlas.api:app` imports this. Building the app is cheap: models load
# in the lifespan hook, when the server starts. Tests call create_app() directly.
app = _lazy_app()
