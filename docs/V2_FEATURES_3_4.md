# Atlas v2, features 3 and 4: what was built, why, and what was left out

Feature 3 is an observable, comparable pipeline: tracing plus side-by-side experiments. Feature 4 is a deployed public demo: FastAPI, Docker, CI on every change, and Azure. This doc explains each choice, the alternatives that were weighed, and why they lost. The aim is that you can defend every line of it in an interview.

**Status:** all code is written and tested without network access (123 tests). CI runs the tests and builds and smoke-tests the Docker image on GitHub. The pieces that need your accounts are written as step-by-step guides: Azure in [DEPLOY_AZURE.md](DEPLOY_AZURE.md), LangSmith in section 1.5 below, and the Kubernetes trial in [KUBERNETES.md](KUBERNETES.md).

---

## 1. Feature 3: tracing and experiments

### 1.1 The problem it solves

When Atlas gives a bad answer, the failure could sit in any of six places: retrieval missed the paper, the reranker buried it, the context budget cut it, the evidence gate abstained, the model wrote an unsupported claim, or the support checker withheld a good one. Before this change, the only record was one JSON blob per evaluation case. Tracing records each stage as its own step, with its inputs, outputs and latency, nested under the question that caused it. You can then open any bad answer and see where it went wrong.

### 1.2 What was built

| File | What it does |
| --- | --- |
| `src/atlas/tracing.py` | A thin wrapper around LangSmith's `@traceable`. If `langsmith` isn't installed, or `LANGSMITH_TRACING` isn't `true`, it does nothing. |
| `src/atlas/pipeline.py` | `search()` is split into `_retrieve`, `_rerank` and `_pack`, so each becomes its own traced step. `evidence_gate` and `ask` are traced too, and `ask` attaches the config (model, support check, threshold) as metadata. |
| `src/atlas/generation.py` | `generate_answer` (chain), `llm_call` (an `llm` run with token usage, so LangSmith shows cost) and `verify_claims` (shows which claims were shown or withheld, and why). |
| `src/atlas/experiments.py` | `atlas compare a.json b.json` (local, free) and `atlas experiment` (LangSmith datasets and experiments). |
| `src/atlas/graph.py` | An optional LangGraph version of the same pipeline (`atlas ask --graph`). |

A trace for one question looks like this:

```
atlas.ask                      chain     metadata: generation_model, support_check, min_rerank_score, ...
├─ search                      chain
│  ├─ retrieve                 retriever  20 candidates, shown as documents
│  ├─ rerank                   chain      same 20, reordered, with scores
│  └─ pack_context             chain      the 4 passages the model will see
├─ evidence_gate               chain      {"proceed": true}
└─ generate_answer             chain
   ├─ llm_call                 llm        tokens in/out, cost, which model actually served it
   └─ verify_claims            parser     shown claims, withheld claims with reasons
```

### 1.3 Decisions and alternatives

**LangSmith first, LangGraph only as a thin option.** This follows the plan in `V2_DECISIONS.md`. The value of feature 3 is seeing inside each run and comparing runs. A graph framework gives neither of those; LangSmith gives both.

| Option | Why it was or wasn't chosen |
| --- | --- |
| **LangSmith `@traceable`** (chosen) | Wraps plain Python functions, so the pipeline code barely changed. Understands `retriever` and `llm` run types, so it renders documents and computes token cost. Has datasets and experiment comparison built in, which is the other half of feature 3. The free Developer plan covers a student project. It is also the tool named in the design doc and in many job ads. |
| OpenTelemetry + Jaeger/Grafana Tempo | Vendor-neutral, and the right answer for a company's general backend tracing. But it knows nothing about LLMs: no token or cost view, no datasets, no experiment comparison. You'd build all of that yourself. Worth knowing; overkill here. |
| Langfuse (open source, self-hostable) | The closest alternative, with a very similar feature set. Self-hosting means running Postgres and ClickHouse for a demo, and its cloud tier is similar to LangSmith's. The design doc names LangSmith, so there was no reason to switch. Because tracing sits behind `tracing.py`, swapping later is a change to one file. |
| Arize Phoenix | Good for local trace viewing and evals. Its strength is OpenTelemetry-based instrumentation of frameworks, and Atlas uses none. |
| Weights & Biases Weave | Strong if the team already lives in W&B, for example for feature 5's LoRA runs. Could be revisited then. |
| `wrap_openai` / `wrap_anthropic` client wrappers | LangSmith can wrap SDK clients to trace calls automatically. Not used: the Claude path uses `beta.messages.parse` with server-side fallbacks, and wrapper coverage of newer SDK features lags. Tracing `_call` by hand gives the same token and cost view with no compatibility risk. |

**Tracing is opt-in and does nothing by default.** The decorator returns the original function if `langsmith` is missing, and LangSmith itself sends nothing unless `LANGSMITH_TRACING=true`. Tests, CI and the Streamlit app are unchanged. This avoids two classic mistakes: tests that try to reach a tracing server, and a hard dependency on a third-party service.

**What goes into a trace is trimmed on purpose.** Every traced step has `process_inputs` / `process_outputs` functions. Without them LangSmith would try to serialise `self` (model weights) and twenty full chunks per stage. The trimmed version is cheaper, loads faster, and is easier to read.

**Privacy on the public demo.** Live demo questions are traced only if you give the server a LangSmith key. The visitor is a salted hash of the IP address, never the address itself, and the UI tells visitors that questions are logged and asks for no personal or patient data. A public medical-adjacent demo should say this out loud.

### 1.4 Experiments: comparing configurations

Two ways, because they answer different questions:

1. **`atlas compare` (local, free, offline).** Run `evaluate --output` once per configuration, then compare:
   ```bash
   ATLAS_GENERATION_MODEL=claude-haiku-5-5 python -m src.atlas.cli evaluate \
     --documents data/pubmedqa/corpus --cases data/pubmedqa/cases.json --split dev --generate --output reports/haiku.json
   ATLAS_GENERATION_MODEL=claude-sonnet-5-5 python -m src.atlas.cli evaluate ... --output reports/sonnet.json
   python -m src.atlas.cli compare reports/haiku.json reports/sonnet.json
   ```
   The table shows each metric with its 95% interval and flags whether the intervals overlap. That last column matters most. With 50 dev cases, a 4-point gap in abstention is usually noise, and the table says so instead of letting you pick a winner by accident.

2. **`atlas experiment` (LangSmith).** Uploads the dev cases once as a dataset (`atlas-pubmedqa-dev`), runs Atlas over it, and scores every case with four evaluators: gold paper in context, correct abstention, false abstention, and claim-support rate. In the LangSmith UI you select two experiments and get a case-by-case diff, with a click-through to each trace. This is the better tool for *why* questions, such as "which cases did Sonnet get right that Haiku didn't?"

Why not only LangSmith? Because the local report is the record of truth (it lives in the repo, works offline, and includes RAGAS and the confidence intervals), and LangSmith is the microscope. Why not only local? Because reading 50 JSON rows to find the five cases that changed is slow, and that is exactly what the comparison view is for.

### 1.5 Turning tracing on (your account)

1. Sign up at [smith.langchain.com](https://smith.langchain.com) (the free Developer plan is enough).
2. **Settings → API Keys → Create API Key** (a personal access token).
3. Add to `.env`:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=lsv2_...
   LANGSMITH_PROJECT=atlas-dev
   ```
4. Run one question, then open the `atlas-dev` project in LangSmith:
   ```bash
   python -m src.atlas.cli ask "Is perforation of the appendix a risk factor for tubal infertility?" --documents data/pubmedqa/corpus
   ```
5. Experiments: `python -m src.atlas.cli experiment --split dev --limit 10 --prefix sonnet` (start with `--limit` to check cost), then the **Datasets & Experiments** tab.

### 1.6 LangGraph: built, but kept optional

`src/atlas/graph.py` builds the same pipeline as a LangGraph `StateGraph`, with the evidence gate as a real conditional edge:

```
retrieve → rerank → pack_context → evidence_gate ─┬─ enough evidence → generate → END
                                                  └─ too weak ───────→ abstain  → END
```

It took about 100 lines because every node reuses the traced methods on `Atlas`. Tests check that it gives the same answer as `Atlas.ask` and takes the abstain branch when the gate fires.

**Why the API doesn't use it.** Today the pipeline is a straight line with one `if`. A graph adds a dependency and a layer of indirection without changing behaviour. LangGraph starts earning its keep when there are loops or several branches, for example:

* gate fails → rewrite the query → retrieve again (at most twice)
* claims withheld → ask a stronger model → verify again
* human review step before an answer is shown (LangGraph's checkpointing and interrupts)

Each of those is a new node and an edge in `graph.py`. So the graph is ready for the day you add one, and you can say in an interview, accurately, that you chose not to put a framework in the hot path until it paid for itself.

| Alternative | Why not |
| --- | --- |
| LangGraph as the main pipeline now | Adds risk to the deployed path for no behaviour change. |
| LangChain LCEL chains | Would mean rewriting retrieval, reranking and generation as LangChain components and giving up the custom claim checks' clarity. |
| Prefect / Airflow / Temporal | Workflow orchestrators for batch jobs and long-running tasks. Right for the weekly "what's new" refresh job later, wrong for a sub-second request path. |

---

## 2. Feature 4: the deployed demo

### 2.1 What was built

| Piece | File(s) |
| --- | --- |
| API service | `src/atlas/api.py`, `src/atlas/static/index.html` |
| Container image | `Dockerfile`, `.dockerignore`, `scripts/warm_cache.py` |
| CI on every push and PR | `.github/workflows/ci.yml` |
| Continuous deploy to Azure | `.github/workflows/deploy.yml`, `deploy/azure/setup.sh`, `docs/DEPLOY_AZURE.md` |
| Local Kubernetes trial | `k8s/deployment.yaml`, `k8s/secrets.example.yaml`, `docs/KUBERNETES.md` |
| Split requirements | `requirements-core.txt` (shared), `requirements.txt` (+Streamlit), `requirements-api.txt` (+FastAPI), `requirements-graph.txt` (+LangGraph) |

### 2.2 The fixed collection

The demo answers over the **950 PubMedQA abstracts** already in `data/pubmedqa/corpus` (MIT licence, conclusions removed as in the original benchmark). This follows the earlier decision to use a fixed open collection instead of uploads (licensing, cost, abuse, privacy). Reasons for this collection specifically:

* It is the same corpus the evaluation measures, so the demo's quality numbers are honest about what visitors see.
* It is already in the repo and licensed for redistribution, so it can be baked into a public image.
* Every source is a PubMed ID, so citations link straight to the paper on PubMed.

The decisions doc also suggested adding 200 to 500 recent PMC open-access papers on two or three topics to tell the "fast-changing field" story. That is still a good stretch goal: it means adding a folder of `.txt` files and rebuilding the image. It wasn't done now because those papers have no evaluation labels yet, and an unmeasured corpus in the demo would undercut the measured-quality story.

### 2.3 The API (`src/atlas/api.py`)

| Endpoint | Purpose |
| --- | --- |
| `GET /` | One-page UI: sample questions, answer with clickable citations, withheld claims, retrieved passages |
| `GET /healthz` | Liveness: the process is up. Always 200, even if loading failed, so the error stays visible |
| `GET /readyz` | Readiness: 200 only once the index is loaded; 503 with the error otherwise |
| `GET /api/info` | Corpus size, model, remaining questions, sample questions, disclaimer |
| `POST /api/search` | Retrieval only. No language model, no cost. Also the fallback when no API key is configured |
| `POST /api/ask` | Full grounded answer with citations |

Design points worth knowing:

* **Load once at start-up (`lifespan`), not per request.** Models and the index take seconds to load and about 1 GB of RAM.
* **Liveness vs readiness.** If they were the same check, a slow model load would make the platform kill and restart the container in a loop. Separating them is standard practice on Kubernetes and Container Apps.
* **A lock around the CPU models, not around the LLM call.** The embedding and reranking models share one CPU, so searches run one at a time, which takes milliseconds. The LLM call takes seconds and is network-bound, so it runs outside the lock and many can be in flight at once.
* **Spend control in layers:** (1) an answer cache, so a repeated question costs nothing and doesn't use up anyone's quota; (2) a per-visitor daily cap (default 20); (3) a global daily cap (default 500). With Sonnet 5.5 at about $0.012 per answer, the worst case is about $6 a day. A 429 response includes `Retry-After`.
* **Sample questions come only from the dev split.** The test split stays unseen, so quoted test numbers aren't contaminated by people (or you) tuning against the demo.
* **No API key, still useful.** Without a key the service runs in retrieval-only mode, which is also what CI uses to smoke-test the image with no secrets.
* **Plain HTML UI, not Streamlit, for the public demo.** Streamlit keeps a websocket session per visitor and reruns the script on each interaction. That's great for the local research tool, but heavy for a public page that must start fast and stay cheap. The existing Streamlit app is unchanged for local use.

| Alternative | Why not |
| --- | --- |
| Flask | Works, but FastAPI gives request validation (Pydantic), OpenAPI docs at `/docs`, and async lifespan hooks with less code. It's also what the design doc names. |
| Serve the Streamlit app publicly | See above: per-visitor sessions, slow cold start, hard to rate-limit per request. |
| React/Next.js front end | A build pipeline and a second deployable for a one-page UI. Not worth it before the demo. |
| Redis for rate limits and cache | The right answer at two or more replicas. With one replica, in-memory is simpler and has no extra cost or failure mode. `KUBERNETES.md` shows what breaks at two replicas, as an exercise. |
| Slowapi / fastapi-limiter | Generic per-route limiters. The demo needs "cache hits are free" and a global budget, which are about 40 lines to write by hand, with tests. |

### 2.4 The image (`Dockerfile`)

* **Two stages.** The build stage installs packages and downloads weights; the runtime stage copies only the virtualenv, weights and app, and runs as a non-root user.
* **CPU-only PyTorch.** Installing `sentence-transformers` from PyPI pulls the CUDA build of PyTorch and several GB of GPU libraries. The CPU wheel from PyTorch's own index keeps the image to roughly 2 GB instead of 6+.
* **Weights, tokenizer data and the embedding index baked in.** `scripts/warm_cache.py` runs during the build. At runtime `HF_HUB_OFFLINE=1`, so the container never downloads anything at start-up. That's faster, and it can't break because Hugging Face is slow or down. This also fixes the QC finding about tiktoken needing a cached file: `TIKTOKEN_CACHE_DIR` is filled at build time.
* **Dependencies copied before source code,** so editing code reuses the cached dependency layer and rebuilds in seconds.
* **One Uvicorn worker.** A second worker would double memory and split the rate-limit counters. Scale with replicas instead.

| Alternative | Why not |
| --- | --- |
| Download models at container start | Each cold start would depend on Hugging Face and take longer. Scale-to-zero would become painful. |
| Mount the index from Azure Files | More moving parts for 950 documents that fit in the image. Worth it only if the corpus grows to many GB. |
| ONNX / quantised models to shrink the image | A real improvement (maybe 2 GB → under 1 GB), but it changes retrieval numbers slightly, so it needs a re-evaluation first. A good post-demo task. |
| Alpine base image | PyTorch and tokenizers wheels target glibc. Alpine uses musl and would mean compiling from source. |

### 2.5 CI (`.github/workflows/ci.yml`)

Runs on every push to any branch and on every pull request:

1. **tests:** Python 3.12, CPU PyTorch, `pytest`. API keys are explicitly blanked and tracing turned off, so a test can never spend money or send data by accident.
2. **docker-smoke:** builds the real image (with GitHub's build cache), starts it with **no secrets**, waits for `/readyz`, and runs a real retrieval query against the baked index. This proves the image starts, the weights are present offline, and the index matches the corpus. A green unit-test run doesn't prove any of that.

`concurrency` cancels superseded runs on the same branch, which saves CI minutes.

| Alternative | Why not |
| --- | --- |
| Run the paid evaluation (LLM calls) in CI | Costs money on every push and is flaky because of provider latency. Keep paid evals manual (`evaluate --generate`), or later a weekly scheduled job with a budget. |
| Python version matrix | The service runs one Python version (3.12, in the image). A matrix multiplies CI time for no benefit to a deployed app. |
| Azure Pipelines | GitHub Actions is where the code already lives, it's free for public repos, and it's what the design doc names. |

### 2.6 Deploy (`.github/workflows/deploy.yml` + `deploy/azure/setup.sh`)

* **Azure Container Apps** runs the container, with HTTPS, a public URL, scale-to-zero, secrets and revisions.
* **GitHub Container Registry** stores the image. It's free for public images and lives next to the code.
* **OIDC instead of stored Azure credentials.** GitHub issues a short-lived token per job; Azure trusts only this repository's `demo` environment, scoped to one resource group. Nothing in GitHub secrets can be used to log in from anywhere else. This is the current recommended practice, and a good interview talking point.
* **Two jobs:** `image` (always on `main`) and `rollout` (skipped until you set `AZURE_DEPLOY_ENABLED=true`). Merging the PR before Azure exists does no harm.
* **Smoke test after rollout:** the job fails if the new revision doesn't become ready, and prints the URL in the run summary.

| Alternative | Why not |
| --- | --- |
| Azure App Service (Web App for Containers) | Also fine. No scale-to-zero, and the always-on plans cost more for the same memory. Container Apps maps directly to the Kubernetes concepts (revisions, probes, replicas) you'll talk about. |
| Azure Kubernetes Service (AKS) | You'd run and pay for a cluster (nodes always on) for one container. Container Apps is Kubernetes managed for you. |
| Azure Container Registry (ACR) | About $5/month for Basic, plus registry credentials or a managed identity. GHCR is free for public images. Switch if the image ever needs to be private. |
| Bicep/Terraform for the infrastructure | The better long-term practice (infrastructure as code, reviewable). For five resources created once, a commented `az` script is easier to read and learn from. Converting `setup.sh` to Bicep would be a good follow-up exercise. |
| Service principal secret in GitHub (`AZURE_CREDENTIALS`) | The older pattern. It's a long-lived password that works from anywhere if leaked. OIDC removes it. |
| Hugging Face Spaces / Render / Fly.io | Cheaper or simpler, but the design doc targets Azure (and your student credit), and Azure is on the job ads you're aiming at. |

### 2.7 Local Kubernetes (optional)

`k8s/deployment.yaml` runs the same image on kind or minikube, with startup, liveness and readiness probes, resource requests and limits, and a non-root security context. `KUBERNETES.md` has three short experiments: remove the startup probe, scale to two replicas, and set the memory limit too low. Each one breaks something instructive. This is for learning; Container Apps is the production path, so the manifests don't need an ingress controller, HPA or Helm chart.

---

## 3. What was verified, and what wasn't

| Verified | How |
| --- | --- |
| Trace tree: every stage present, nested correctly, with `retriever`/`llm` run types and token usage | `tests/test_orchestration.py`, with a mock LangSmith client |
| Experiment upload, evaluators and the comparison table | Same file, with no network |
| LangGraph gives the same result as `Atlas.ask` and takes the abstain branch | Same file |
| API: answers, citations and PubMed links, cache, per-visitor and global caps, 422/502/503 paths, readiness on failed start-up | `tests/test_api.py` (10 tests, stub models, mocked LLM) |
| Full suite on GitHub's runners | CI `tests` job |
| Image builds, starts offline and serves retrieval over the real 950-abstract index | CI `docker-smoke` job |

| Not verified here | Why / next step |
| --- | --- |
| Live traces in LangSmith | Needs your key; follow 1.5 (5 minutes) |
| Live answers from Claude in the container | Needs your key; run the image locally with `-e ANTHROPIC_API_KEY=...` |
| The Azure deployment itself | Needs your subscription; follow DEPLOY_AZURE.md |
| Load behaviour | Planned for week 7: e.g. `hey -n 200 -c 10` against `/api/search` to measure p95 latency on one vCPU |

## 4. Suggested order from here

1. Merge PR 1, then this PR (it is stacked on PR 1's branch).
2. Turn on LangSmith locally (section 1.5) and run the model bakeoff from `V2_DECISIONS.md` with `atlas compare`. Set `ATLAS_GENERATION_MODEL` in Azure to the winner.
3. Follow DEPLOY_AZURE.md with `MIN_REPLICAS=0` while building.
4. Week 7: probes in the portal, budget alert, a small load test. Week 8: switch to `MIN_REPLICAS=1` and polish.
