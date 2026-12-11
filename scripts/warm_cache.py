"""Download model weights and build the embedding index ahead of time.

Run during `docker build` (see Dockerfile) so the container starts warm:

* Hugging Face weights for the embedding and reranking models go to $HF_HOME.
* The tiktoken encoding used to budget context goes to $TIKTOKEN_CACHE_DIR.
* The corpus embeddings go to $ATLAS_CACHE_DIR, keyed by model and text, so the
  service finds them on start-up instead of re-encoding ~1,000 abstracts.

Usage: python scripts/warm_cache.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.atlas.api import Settings, default_atlas_factory  # noqa: E402


def main():
    settings = Settings.from_env()
    start = time.perf_counter()
    atlas, documents = default_atlas_factory(settings)
    # Exercise query-time code paths once so nothing is fetched lazily later.
    atlas.search("Does this warm-up query run?")
    print(f"Indexed {documents} documents into {len(atlas.retriever.chunks)} chunks "
          f"in {time.perf_counter() - start:.1f}s; cache at {settings.cache_dir}")


if __name__ == "__main__":
    main()
