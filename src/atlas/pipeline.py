"""Connect ingestion, chunking, retrieval, reranking, context, and generation."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .chunking import Chunk, split_tokens
from .config import AtlasConfig
from .context import Passage, pack_context
from .generation import GenerationResult, make_generator
from .support import build_support_checker
from .ingestion import Document, load_documents
from .retrieval import Retriever
from .reranking import Reranker
from .grades import chunk_id
from . import tracing


@dataclass
class SearchResult:
    question: str
    dense: list[tuple[Chunk, float]]
    reranked: list[tuple[Chunk, float]]
    passages: list[Passage]
    timings_ms: dict[str, float]
    generation: GenerationResult | None = None

    def to_dict(self):
        def results(items):
            return [{"chunk_id": chunk_id(chunk), "source": chunk.source, "start": chunk.start, "end": chunk.end,
                     "text": chunk.text, "score": score} for chunk, score in items]
        return {
            "question": self.question,
            "generation": self.generation.to_dict() if self.generation else None,
            "context": [
                {"id": p.id, "source": p.chunk.source, "start": p.chunk.start,
                 "end": p.chunk.end, "text": p.chunk.text, "rerank_score": p.score}
                for p in self.passages
            ],
            "dense": results(self.dense), "reranked": results(self.reranked),
            "timings_ms": self.timings_ms
        }


class Atlas:
    def __init__(self, config: AtlasConfig | None = None, *, cache_dir=None,
                 retriever=None, reranker=None, generator=None, encoding=None):
        self.config = config or AtlasConfig()
        self.retriever = retriever or Retriever(
            self.config.embedding_model, cache_dir=cache_dir
        )
        self.reranker = reranker or Reranker(self.config.reranking_model)
        self.generator = generator or make_generator(
            self.config.generation_model, provider=self.config.generation_provider or None,
            max_output_tokens=self.config.max_output_tokens,
            effort=self.config.generation_effort or None,
            support_checker=build_support_checker(self.config.support_check),
        )
        if encoding is None:
            import tiktoken
            try:
                encoding = tiktoken.encoding_for_model(self.config.generation_model)
            except KeyError:
                # Newer OpenAI models and all Claude models are unknown to tiktoken.
                # o200k_base is only used to budget the packed context, so a close
                # approximation is fine; context_tokens leaves headroom.
                encoding = tiktoken.get_encoding("o200k_base")
        self.encoding = encoding
        self.index_ms = 0.0

    def index_documents(self, documents: list[Document]):
        start = perf_counter()
        tokenizer = self.retriever.model.tokenizer
        safe_limit = (self.retriever.model.max_seq_length
                      - tokenizer.num_special_tokens_to_add(pair=False))
        budget = min(self.config.chunk_tokens, safe_limit)
        if self.config.overlap_tokens >= budget:
            raise ValueError("Chunk overlap exceeds this embedding model's safe input budget.")
        chunks = [
            chunk for document in documents
            for chunk in split_tokens(document.text, document.source, tokenizer,
                                      budget, self.config.overlap_tokens)
        ]
        self.retriever.index(chunks)
        self.index_ms = (perf_counter() - start) * 1000

    def index_path(self, path: str | Path):
        self.index_documents(load_documents(path))

    # Each stage is its own method so that LangSmith shows it as its own run,
    # with its own inputs, outputs and latency, nested under the request.
    @tracing.traced("retrieve", run_type="retriever", process_inputs=tracing.drop_self,
                    process_outputs=tracing.chunk_documents)
    def _retrieve(self, question: str):
        tracing.add_metadata(embedding_model=self.config.embedding_model,
                             k=self.config.candidate_k)
        return self.retriever.search(question, k=self.config.candidate_k)

    @tracing.traced("rerank", process_inputs=tracing.drop_self,
                    process_outputs=tracing.chunk_documents)
    def _rerank(self, question: str, dense):
        tracing.add_metadata(reranking_model=self.config.reranking_model)
        return self.reranker.rerank(question, dense, k=len(dense))

    @tracing.traced("pack_context", process_inputs=tracing.drop_self,
                    process_outputs=tracing.passage_documents)
    def _pack(self, reranked):
        return pack_context(
            reranked, self.encoding, self.config.context_tokens, self.config.context_k
        )

    @tracing.traced("search", process_inputs=tracing.drop_self,
                    process_outputs=lambda result: {
                        "passages": len(result.passages),
                        "top_rerank_score": max((p.score for p in result.passages), default=None),
                        "timings_ms": result.timings_ms})
    def search(self, question: str) -> SearchResult:
        tokenizer = self.retriever.model.tokenizer
        query_limit = min(64, self.retriever.model.max_seq_length
                          - tokenizer.num_special_tokens_to_add(pair=False))
        if not question.strip() or len(tokenizer.encode(
                question, add_special_tokens=False)) > query_limit:
            raise ValueError(f"Use a nonempty question of at most {query_limit} embedding tokens.")
        start = perf_counter()
        dense = self._retrieve(question)
        retrieved_at = perf_counter()
        reranked = self._rerank(question, dense)
        reranked_at = perf_counter()
        passages = self._pack(reranked)
        finished = perf_counter()
        return SearchResult(question, dense, reranked, passages, {
            "retrieval": (retrieved_at - start) * 1000,
            "reranking": (reranked_at - retrieved_at) * 1000,
            "context": (finished - reranked_at) * 1000,
        })

    @tracing.traced("evidence_gate", process_inputs=tracing.drop_self,
                    process_outputs=lambda reason: {"proceed": reason is None, "reason": reason})
    def evidence_gate(self, result: SearchResult) -> str | None:
        """Reason to abstain before generation, or None to proceed."""
        threshold = self.config.min_rerank_score
        if threshold is None or not result.passages:
            return None
        best = max(passage.score for passage in result.passages)
        if best < threshold:
            return (f"The best passage scored {best:.2f}, below the evidence threshold "
                    f"{threshold:.2f}; Atlas did not ask the model.")
        return None

    def generate(self, result: SearchResult) -> SearchResult:
        start = perf_counter()
        gate = self.evidence_gate(result)
        if gate:
            result.generation = GenerationResult(
                status="insufficient_evidence", reason=gate,
                model=getattr(self.generator, "model", ""),
                provider=getattr(self.generator, "provider", ""),
            )
        else:
            result.generation = self.generator.generate(result.question, result.passages)
        result.timings_ms["generation"] = (perf_counter() - start) * 1000
        result.timings_ms["total"] = sum(
            value for key, value in result.timings_ms.items() if key != "total"
        )
        return result

    def trace_metadata(self) -> dict:
        """Config values attached to every trace, so runs can be filtered and compared."""
        config = self.config
        return {"generation_model": config.generation_model,
                "support_check": config.support_check,
                "min_rerank_score": config.min_rerank_score,
                "chunk_tokens": config.chunk_tokens, "context_k": config.context_k,
                "candidate_k": config.candidate_k}

    @tracing.traced("atlas.ask", process_inputs=tracing.drop_self,
                    process_outputs=lambda result: {
                        "status": result.generation.status if result.generation else None,
                        "answer": result.generation.answer if result.generation else None,
                        "timings_ms": result.timings_ms})
    def ask(self, question: str) -> SearchResult:
        tracing.add_metadata(**self.trace_metadata())
        return self.generate(self.search(question))
