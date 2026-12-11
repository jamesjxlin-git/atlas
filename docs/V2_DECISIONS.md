# Atlas v2: decisions and plan

Written 2026-12-10 against the Atlas v2 design doc. Target: public demo of features 1 to 4 by **2027-02-07**.

## Answers to the three open questions

### 1. Which public QA dataset for the 100+ question set? → PubMedQA (PQA-L), now built

`data/pubmedqa/` holds a 200-case set built by `scripts/build_pubmedqa_eval.py` from PubMedQA's 1,000 expert-labelled questions (MIT licence, safe to ship in a public repo):

| Part | Count | How it is labelled |
| --- | --- | --- |
| Answerable | 150 (83 yes, 50 no, 17 maybe) | Gold abstract is in the 950-abstract corpus; relevance is document-level |
| Unanswerable | 50 | Gold abstract held out of the corpus, so Atlas should abstain |
| Split | 50 dev / 150 test | Tune on dev (prompt, evidence threshold); quote test scores |

Each case keeps PubMedQA's reference long answer and yes/no/maybe decision for later answer-quality scoring. Abstract conclusions are left out of the corpus, as in PubMedQA, so answers have to come from the results text.

Why this one over the alternatives:

* **BioASQ** fits best on paper (snippets plus ideal answers), but it needs registration and its terms limit redistribution, so it can't live in a public repo. Use it privately later as a second test set if you want one.
* **SciFact** (claims plus rationale sentences) is the right tool to measure the *support checker itself*, not the end-to-end system. Its licence is non-commercial; check it before you ship it.
* **QASPER** is full-text QA, but over NLP papers, not biomedical ones.

Known limits, also in `MANIFEST.json`: relevance is per document, not per passage. Held-out labels are automatic (a near-duplicate filter runs, but review about 20 by hand before quoting abstention numbers). Questions come from paper titles, which makes retrieval a bit easier than real clinician questions. The existing 6 human-reviewed real-paper questions stay as a separate, harder set.

For feature 5, PubMedQA's 211k artificially labelled PQA-A questions make a natural LoRA or reranker training set, with PQA-L kept as the untouched test set.

### 2. Which language model gives the best faithfulness for the cost? → decide by a bakeoff on the dev split; it costs a few dollars

Estimated cost per answer, at about 3,500 input and 500 output tokens with list prices checked 2026-12-10:

| Model | $ / 1M in / out | ≈ per answer | ≈ per 200-case run |
| --- | --- | --- | --- |
| Claude Haiku 5.5 | 0.10 / 0.50 | $0.0006 | $0.12 |
| GPT-5 mini | 0.25 / 2.00 | $0.002 | $0.40 |
| Claude Sonnet 5.5 | 2.00 / 10.00 | $0.012 | $2.40 |
| Claude Opus 5.5 | 4.00 / 20.00 | $0.024 | $4.80 |

At these prices cost won't decide this for evaluation, or for a demo capped at around 20 questions per visitor. What will decide it is **faithfulness, correct abstention and false-abstention rate on the same 50 dev cases**. Run Haiku 5.5, Sonnet 5.5 and GPT-5 mini, judge them with a model from the other provider, and pick the cheapest model within about 2 points of the best on faithfulness and abstention.

My prior is that Sonnet 5.5 will be the demo default, with Haiku 5.5 as the budget fallback. Treat that as a guess until the bakeoff runs. Also track the refusal rate: Claude's safety classifiers can decline some biomedical text, so the Claude generator turns on server-side fallbacks (Opus and Sonnet) and the eval reports `refused` separately.

### 3. Fixed collection or user uploads for the demo? → fixed collection for the public demo; uploads stay a local feature

* **Licensing:** a fixed open-access collection (the PMC OA subset, CC-BY) is the only way to show full passages publicly without a rights question.
* **Cost and abuse:** no arbitrary PDFs on a public server, no parser exploits, and a predictable token spend.
* **Speed:** the index is precomputed and baked into the image, so the container starts warm.
* **Privacy:** a public demo shouldn't invite clinicians to upload anything with patient data in it.
* **Measured:** the demo runs on the same pipeline and corpus type the eval scores.

Suggested demo corpus: the PubMedQA abstracts, plus 200 to 500 recent OA papers on two or three clinical topics, to tell the "fast-changing field" story. A weekly refresh job that diffs new papers against the last run would also close the "what's new" gap the October QC found. That's a stretch goal, not core.

## Priority and timeline flags

1. **Feature 1 was further along than the doc says.** v1 already had a structured claim schema, verbatim quote checks and abstention. The real gaps were semantic support (a real quote can sit under a wrong claim, for example "600 students" against a quote that says 500) and measurement. Both are built now (see below), so the doc can say so.
2. **LangGraph is the riskiest low-value item.** The pipeline is a straight five-step line, and a graph framework adds little to it. The value in feature 3 is **tracing and side-by-side experiments**. Recommendation: add LangSmith `@traceable` (or OpenTelemetry) to the existing stages, about 1 to 2 days. Wrap them in LangGraph only if time remains, about 2 to 3 days as a thin wrapper.
3. **Tune on dev, report on test.** The new evidence threshold and any prompt changes overfit if you tune and report on the same cases. The split exists for this.
4. **Small-n honesty.** The current "5 of 5" has a 95% Wilson interval of 57% to 100%. Say that in the doc; it shows why goal 2 matters.
5. **Deployment size.** sentence-transformers plus CPU torch makes an image of about 2 GB. Use the CPU-only torch wheel, bake model weights and the index into the image, and keep one warm replica on Azure Container Apps (check your student credit covers it).
6. **Holidays.** Plan the last two weeks of December at half speed.

### Suggested schedule

| Week | Dates | Work |
| --- | --- | --- |
| 1 | Dec 10–16 | Features 1 and 2 code (done). On your machine: retrieval eval on PubMedQA (free), then the model bakeoff on dev (under $10) |
| 2 | Dec 17–23 | Choose the model; calibrate the evidence threshold on dev; hand-review 20 held-out and 20 answered cases; try `lexical+nli`; freeze baseline test numbers |
| 3–4 | Dec 24–Jan 6 | Tracing on every stage (LangSmith); experiment comparison; LangGraph only if ahead |
| 5–6 | Jan 7–20 | FastAPI service, Dockerfile, GitHub Actions running tests on each push |
| 7 | Jan 21–27 | Azure deploy, per-visitor cap, answer cache, load test |
| 8 | Jan 28–Feb 3 | Demo polish, disclaimer ("evidence, not clinical advice"), README numbers |
| — | Feb 4–7 | Buffer |

## What was built in this pass (features 1 and 2)

* `src/atlas/generation.py`: provider-agnostic generators. `OpenAIGenerator` (the v1 code, unchanged behaviour) and the new `ClaudeGenerator` share one schema and validation path. `make_generator` picks the provider from the model name. Claims are now checked **one at a time**: Atlas withholds unsupported claims, lists them with reasons, shows the verified ones, and abstains if none survive (new status `unsupported`).
* `src/atlas/support.py`: claim-to-passage support checks after the quote check. `lexical` (the default) checks that numbers appear in the quotes, that a negated claim has negated evidence, and that most key terms are covered. `nli` is an optional entailment cross-encoder.
* `src/atlas/pipeline.py`: an optional **evidence gate** (`ATLAS_MIN_RERANK_SCORE`) abstains before calling the model when retrieval is weak. Unknown model names fall back to the `o200k_base` tokenizer instead of crashing (QC item).
* `src/atlas/evaluation.py` and `src/atlas/stats.py`: document-level relevance (`expected_sources`), 95% intervals on every metric (Wilson for 0/1 metrics, seeded bootstrap otherwise), abstention, false-abstention and claim-support rates, and a suggested evidence threshold.
* `src/atlas/faithfulness.py`: RAGAS 0.4 faithfulness and answer relevancy on answered cases, with a cross-provider judge by default and RAGAS telemetry off.
* CLI: `evaluate --split dev|test --ragas --judge-model --limit`.
* Tests: 104 pass (68 from before, 36 new), with no network and no model downloads.

**Not verified here:** live model calls, MiniLM retrieval on the new corpus, and the NLI model. The sandbox this was built in can't reach Hugging Face, OpenAI or a funded Anthropic key, so the first real run is the next step on your machine.
