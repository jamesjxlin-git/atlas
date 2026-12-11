"""Claim-to-passage support checks that run after the verbatim quote check.

The quote check proves that each cited quote exists in its passage. It does not
prove that the quote supports the claim: a model can copy a real sentence and
then write a claim with a different number or a dropped "not". The checkers in
this module look at the claim against its cited quotes and passages and decide
whether Atlas may show it.

Two checkers ship:

* ``LexicalSupportChecker``: no model, no network. Numbers in the claim must
  appear in the cited evidence, a negated claim needs negated evidence, and most
  content words must be grounded. Catches the common failure modes cheaply.
* ``NLISupportChecker``: a small natural-language-inference cross-encoder
  scores whether the cited evidence entails the claim. Optional; needs a model
  download the first time.

``CompositeSupportChecker`` runs several checkers and requires all to pass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:\s?%)?")
WORD = re.compile(r"[a-z][a-z\-']+")
NEGATIONS = {
    "not", "no", "never", "none", "neither", "nor", "without", "cannot", "lack",
    "lacks", "lacked", "absence", "absent", "fail", "fails", "failed", "unable",
    "insufficient", "doesn't", "didn't", "don't", "isn't", "wasn't", "weren't",
    "aren't", "won't", "hasn't", "haven't", "hadn't", "neither", "non",
    "unlikely", "nonsignificant", "non-significant", "insignificant",
}
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "were", "was", "are", "is",
    "been", "being", "have", "has", "had", "which", "their", "there", "these",
    "those", "than", "then", "into", "also", "such", "they", "them", "its", "our",
    "who", "whom", "what", "when", "where", "while", "will", "would", "could",
    "should", "may", "might", "can", "about", "between", "among", "more", "less",
    "most", "some", "other", "each", "both", "only", "over", "under", "after",
    "before", "during", "study", "paper", "authors", "author", "report", "reported",
    "reports", "found", "show", "showed", "shows", "shown", "suggest", "suggests",
    "suggested", "indicate", "indicates", "indicated", "results", "result",
    "evidence", "data", "analysis", "researchers", "participants", "patients",
}


def _numbers(text: str) -> set[str]:
    values = set()
    for match in NUMBER.findall(text):
        value = match.replace(" ", "").replace(",", "")
        # Signs and percent marks vary between PDF text and model output.
        values.add(value.rstrip("%").lstrip("+-"))
    return values


def _stem(word: str) -> str:
    # Deliberately crude: a shared 5-letter prefix treats "recruited" and
    # "recruitment" as the same idea without a stemming dependency.
    return word[:5]


def _content_words(text: str) -> set[str]:
    return {
        _stem(word) for word in WORD.findall(text.casefold())
        if len(word) >= 4 and word not in STOPWORDS
    }


def _has_negation(text: str) -> bool:
    words = set(WORD.findall(text.casefold()))
    return bool(words & NEGATIONS) or "n't" in text.casefold()


@dataclass
class SupportVerdict:
    supported: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    checker: str = ""

    def to_dict(self):
        return {"supported": self.supported, "score": round(self.score, 4),
                "reasons": self.reasons, "checker": self.checker}


class SupportChecker(Protocol):
    name: str

    def check(self, claim: str, quotes: Sequence[str], passages: Sequence[str]) -> SupportVerdict:
        ...


class LexicalSupportChecker:
    """Cheap guards against the most common unsupported-claim patterns.

    ``quotes`` are the exact quotes the model cited. ``passages`` are the full
    cited passages. Numbers must appear in the quotes themselves; content-word
    coverage is measured against the full cited passages so that a short but
    valid quote is not penalised for paraphrase.
    """

    name = "lexical"

    def __init__(self, min_coverage: float = 0.5):
        if not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage must be between 0 and 1.")
        self.min_coverage = min_coverage

    def check(self, claim, quotes, passages):
        reasons = []
        quote_text = " ".join(quotes)
        missing_numbers = sorted(_numbers(claim) - _numbers(quote_text))
        if missing_numbers:
            reasons.append("Numbers not found in the cited quotes: " + ", ".join(missing_numbers))
        if _has_negation(claim) and not _has_negation(quote_text):
            reasons.append("The claim is negated but the cited quotes are not.")
        claim_words = _content_words(claim)
        evidence_words = _content_words(quote_text + " " + " ".join(passages))
        coverage = (len(claim_words & evidence_words) / len(claim_words)) if claim_words else 1.0
        if coverage < self.min_coverage:
            reasons.append(f"Only {coverage:.0%} of the claim's key terms appear in the cited evidence.")
        return SupportVerdict(not reasons, coverage, reasons, self.name)


class NLISupportChecker:
    """Entailment check with a sentence-pair NLI cross-encoder.

    The premise is the cited quotes joined together (falling back to the full
    cited passages when ``use_passages`` is true). The claim is the hypothesis.
    The checker reads label names from the model config, so it works with any
    NLI cross-encoder whose labels include "entailment".
    """

    name = "nli"

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-xsmall", *,
                 model=None, threshold: float = 0.5, use_passages: bool = False):
        self.model_name = model_name
        self._model = model
        self.threshold = threshold
        self.use_passages = use_passages

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            try:
                self._model = CrossEncoder(self.model_name)
            except OSError:
                raise RuntimeError(
                    "Could not load the NLI support model. Check Hugging Face download access."
                ) from None
        return self._model

    def _entailment_index(self) -> int:
        config = getattr(getattr(self.model, "model", None), "config", None)
        labels = getattr(config, "id2label", None) or {}
        for index, label in labels.items():
            if str(label).casefold().startswith("entail"):
                return int(index)
        # Label order used by the sentence-transformers NLI cross-encoders.
        return 1

    def check(self, claim, quotes, passages):
        import numpy as np
        premise = " ".join(passages if self.use_passages else quotes)
        logits = np.asarray(self.model.predict([(premise, claim)]), dtype=float).reshape(1, -1)[0]
        if logits.size == 1:
            probability = float(1 / (1 + np.exp(-logits[0])))
        else:
            exp = np.exp(logits - logits.max())
            probability = float(exp[self._entailment_index()] / exp.sum())
        reasons = [] if probability >= self.threshold else [
            f"Entailment probability {probability:.2f} is below {self.threshold:.2f}."
        ]
        return SupportVerdict(not reasons, probability, reasons, self.name)


class CompositeSupportChecker:
    name = "composite"

    def __init__(self, checkers: Sequence[SupportChecker]):
        if not checkers:
            raise ValueError("Provide at least one support checker.")
        self.checkers = list(checkers)

    def check(self, claim, quotes, passages):
        verdicts = [checker.check(claim, quotes, passages) for checker in self.checkers]
        return SupportVerdict(
            all(v.supported for v in verdicts), min(v.score for v in verdicts),
            [reason for v in verdicts for reason in v.reasons],
            "+".join(v.checker for v in verdicts),
        )


def build_support_checker(mode: str = "lexical") -> SupportChecker | None:
    """Return the checker named by ``ATLAS_SUPPORT_CHECK``: off, lexical, nli, or lexical+nli."""
    mode = (mode or "lexical").strip().casefold()
    if mode in {"off", "none", "0"}:
        return None
    parts = {"lexical": LexicalSupportChecker, "nli": NLISupportChecker}
    names = [name.strip() for name in mode.split("+")]
    if any(name not in parts for name in names):
        raise ValueError("ATLAS_SUPPORT_CHECK must be off, lexical, nli, or lexical+nli.")
    checkers = [parts[name]() for name in names]
    return checkers[0] if len(checkers) == 1 else CompositeSupportChecker(checkers)
