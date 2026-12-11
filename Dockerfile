# syntax=docker/dockerfile:1.7
#
# Atlas demo API. Two stages:
#   build   installs dependencies, downloads model weights and builds the index
#   runtime copies only what the service needs, runs as a non-root user, offline
#
# docker build -t atlas-demo .
# docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... atlas-demo

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS build
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    ATLAS_CACHE_DIR=/app/.cache/embeddings
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# CPU-only PyTorch first. Installing sentence-transformers straight from PyPI
# would pull the CUDA build and several GB of GPU libraries the demo never uses.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
# Dependencies before source code, so editing code doesn't reinstall packages.
COPY requirements-core.txt requirements-api.txt ./
RUN pip install -r requirements-api.txt

COPY src ./src
COPY scripts/warm_cache.py ./scripts/warm_cache.py
COPY data/pubmedqa ./data/pubmedqa
# Bake the weights, tokenizer data and embedding index into the image.
RUN python scripts/warm_cache.py


FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    ATLAS_CACHE_DIR=/app/.cache/embeddings \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2

RUN useradd --create-home --uid 10001 atlas
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/hf /opt/hf
COPY --from=build /opt/tiktoken /opt/tiktoken
COPY --from=build --chown=atlas:atlas /app /app
WORKDIR /app
USER atlas

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

# One worker: the models use ~1 GB of RAM per process, and the rate limits and
# answer cache live in process memory. Scale with replicas, not workers.
CMD ["uvicorn", "src.atlas.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
