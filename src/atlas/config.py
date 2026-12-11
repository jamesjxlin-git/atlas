from dataclasses import dataclass


@dataclass(frozen=True)
class AtlasConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranking_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    generation_model: str = "gpt-4.1-mini-2025-04-14"
    # "openai" or "anthropic"; empty means infer from the model name (claude-* -> anthropic).
    generation_provider: str = ""
    # Claude effort level (low/medium/high); ignored by OpenAI models.
    generation_effort: str = "medium"
    # Claim-to-passage support check after the quote check: off, lexical, nli, lexical+nli.
    support_check: str = "lexical"
    # Abstain without calling the model when the best reranked passage scores
    # below this value. None disables the gate; calibrate it with `evaluate`.
    min_rerank_score: float | None = None
    chunk_tokens: int = 180
    overlap_tokens: int = 32
    candidate_k: int = 20
    context_k: int = 4
    context_tokens: int = 3500
    max_output_tokens: int = 1600

    def __post_init__(self):
        if not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError("Require overlap_tokens < chunk_tokens.")
        if not 0 < self.context_k <= self.candidate_k:
            raise ValueError("Require 0 < context_k <= candidate_k.")
        if self.generation_effort not in {"", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("generation_effort must be low, medium, high, xhigh or max.")
        if self.context_tokens < 100 or self.max_output_tokens < 100:
            raise ValueError("Token budgets must be at least 100.")


def config_from_env(**overrides) -> "AtlasConfig":
    """Build a config from ATLAS_* environment variables; explicit overrides win."""
    import os
    values = {}
    if os.getenv("ATLAS_GENERATION_MODEL"):
        values["generation_model"] = os.environ["ATLAS_GENERATION_MODEL"]
    if os.getenv("ATLAS_GENERATION_PROVIDER"):
        values["generation_provider"] = os.environ["ATLAS_GENERATION_PROVIDER"]
    if os.getenv("ATLAS_GENERATION_EFFORT"):
        values["generation_effort"] = os.environ["ATLAS_GENERATION_EFFORT"]
    if os.getenv("ATLAS_SUPPORT_CHECK"):
        values["support_check"] = os.environ["ATLAS_SUPPORT_CHECK"]
    if os.getenv("ATLAS_MIN_RERANK_SCORE"):
        try:
            values["min_rerank_score"] = float(os.environ["ATLAS_MIN_RERANK_SCORE"])
        except ValueError:
            raise ValueError("ATLAS_MIN_RERANK_SCORE must be a number.") from None
    values.update({key: value for key, value in overrides.items() if value is not None})
    return AtlasConfig(**values)
