"""Build Atlas's biomedical evaluation set from PubMedQA (PQA-L).

PQA-L has 1,000 expert-labelled questions. Each comes from a PubMed abstract:
the question is derived from the title, the abstract minus its conclusion is
the context, and the conclusion is the reference long answer. Data and code
are MIT-licensed: https://github.com/pubmedqa/pubmedqa

What this script writes (all seeded and reproducible):

* ``corpus/<pmid>.txt``: one document per abstract in the retrieval corpus,
  with section labels and without the conclusion (as in PubMedQA).
* ``cases.json``: Atlas evaluation cases.
  - Answerable: the gold abstract is in the corpus. Relevance is
    document-level (``expected_sources``). Each case keeps the reference
    long answer and yes/no/maybe decision for answer-quality scoring.
  - Unanswerable: the abstract is held out of the corpus, so the right
    behaviour is to abstain. Questions whose key terms are largely covered by
    another corpus abstract are skipped, because a neighbour might answer them.
* Every case has ``split``: ``dev`` (25%, for tuning) or ``test`` (report these).
* ``MANIFEST.json``: seed, counts, source hash and label caveats.

Usage:
    curl -L -o ori_pqal.json https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json
    python scripts/build_pubmedqa_eval.py ori_pqal.json data/pubmedqa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
WORD = re.compile(r"[a-z][a-z\-]+")
STOP = {"the", "and", "for", "with", "does", "do", "is", "are", "was", "were", "can", "what",
        "which", "how", "there", "this", "that", "from", "into", "after", "before", "among",
        "between", "patients", "study", "associated", "effect", "role", "have", "has", "its"}


def key_terms(text: str) -> set[str]:
    return {w for w in WORD.findall(text.casefold()) if len(w) >= 4 and w not in STOP}


def document_text(record: dict) -> str:
    labels = record.get("LABELS") or [None] * len(record["CONTEXTS"])
    parts = []
    for label, context in zip(labels, record["CONTEXTS"]):
        parts.append(f"{label}: {context}" if label else context)
    return "\n\n".join(parts)


def stratified_sample(items: list[tuple[str, dict]], n: int, rng: random.Random) -> list[str]:
    by_decision = defaultdict(list)
    for pmid, record in items:
        by_decision[record["final_decision"]].append(pmid)
    total = sum(len(v) for v in by_decision.values())
    chosen = []
    decisions = sorted(by_decision)
    for i, decision in enumerate(decisions):
        pool = sorted(by_decision[decision])
        rng.shuffle(pool)
        share = n - len(chosen) if i == len(decisions) - 1 else round(n * len(pool) / total)
        chosen.extend(pool[:share])
    return chosen


def build(source: Path, out: Path, *, answerable: int = 150, unanswerable: int = 50,
          seed: int = 2027, max_question_words: int = 35, overlap_limit: float = 0.8,
          dev_fraction: float = 0.25) -> dict:
    raw = source.read_bytes()
    data = json.loads(raw)
    eligible = [(pmid, record) for pmid, record in sorted(data.items())
                if len(record["QUESTION"].split()) <= max_question_words]
    rng = random.Random(seed)

    # Choose held-out (unanswerable) questions first, then drop any whose key
    # terms are mostly present in a remaining corpus abstract.
    pool = [pmid for pmid, _ in eligible]
    rng.shuffle(pool)
    terms = {pmid: key_terms(document_text(data[pmid])) for pmid in data}
    held_out, skipped_overlap = [], []
    for pmid in pool:
        if len(held_out) == unanswerable:
            break
        question_terms = key_terms(data[pmid]["QUESTION"])
        if not question_terms:
            continue
        neighbour = max(
            (len(question_terms & terms[other]) / len(question_terms)
             for other in data if other != pmid and other not in held_out),
            default=0.0,
        )
        if neighbour >= overlap_limit:
            skipped_overlap.append(pmid)
            continue
        held_out.append(pmid)
    if len(held_out) < unanswerable:
        raise ValueError("Not enough distinct questions to hold out; lower overlap_limit.")

    held = set(held_out)
    remaining = [(pmid, record) for pmid, record in eligible if pmid not in held]
    answer_ids = stratified_sample(remaining, answerable, rng)

    corpus_dir = out / "corpus"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True)
    corpus_ids = sorted(pmid for pmid in data if pmid not in held)
    for pmid in corpus_ids:
        (corpus_dir / f"{pmid}.txt").write_text(document_text(data[pmid]) + "\n", encoding="utf-8")

    cases = []
    for pmid in sorted(answer_ids):
        record = data[pmid]
        cases.append({
            "id": f"pubmedqa-{pmid}", "dataset": "pubmedqa-pqal", "query": record["QUESTION"],
            "answerable": True, "expected_sources": [f"{pmid}.txt"],
            "reference_answer": record["LONG_ANSWER"], "reference_decision": record["final_decision"],
        })
    for pmid in sorted(held_out):
        record = data[pmid]
        cases.append({
            "id": f"pubmedqa-heldout-{pmid}", "dataset": "pubmedqa-pqal-heldout",
            "query": record["QUESTION"], "answerable": False,
            "reference_answer": record["LONG_ANSWER"], "reference_decision": record["final_decision"],
        })
    # Dev cases are for tuning (prompt, evidence threshold); report test-split scores.
    for group in (True, False):
        members = [case for case in cases if case["answerable"] is group]
        order = list(range(len(members)))
        rng.shuffle(order)
        dev = set(order[:round(len(members) * dev_fraction)])
        for index, case in enumerate(members):
            case["split"] = "dev" if index in dev else "test"
    (out / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    decisions = defaultdict(int)
    for pmid in answer_ids:
        decisions[data[pmid]["final_decision"]] += 1
    manifest = {
        "source": SOURCE_URL, "source_sha256": hashlib.sha256(raw).hexdigest(),
        "license": "MIT (PubMedQA, Jin et al., EMNLP 2019)", "seed": seed,
        "corpus_documents": len(corpus_ids), "answerable_cases": len(answer_ids),
        "unanswerable_cases": len(held_out), "answerable_decisions": dict(sorted(decisions.items())),
        "held_out_skipped_for_overlap": len(skipped_overlap),
        "splits": {name: sum(case["split"] == name for case in cases) for name in ("dev", "test")},
        "max_question_words": max_question_words, "overlap_limit": overlap_limit,
        "caveats": [
            "Relevance is document-level: a hit means a top-k passage came from the gold abstract.",
            "Contexts exclude each abstract's conclusion, as in PubMedQA, so answers need the results text.",
            "Held-out labels are automatic. Another abstract could still partly answer a held-out question; "
            "review a sample by hand before quoting abstention scores.",
            "PubMedQA questions are derived from paper titles, which are not in the corpus.",
            "Tune on split=dev only; quote split=test scores so tuning does not inflate them.",
        ],
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="Path to PubMedQA ori_pqal.json")
    parser.add_argument("out", type=Path, help="Output directory, e.g. data/pubmedqa")
    parser.add_argument("--answerable", type=int, default=150)
    parser.add_argument("--unanswerable", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    manifest = build(args.source, args.out, answerable=args.answerable,
                     unanswerable=args.unanswerable, seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
