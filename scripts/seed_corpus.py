from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import store


def main() -> None:
    corpus_path = ROOT / "samples" / "corpus.json"
    with corpus_path.open("r", encoding="utf-8") as f:
        items = json.load(f)
    print(f"Loading {len(items)} documents from {corpus_path.relative_to(ROOT)}")
    print(f"  collection size before: {store.count()}")
    started = time.perf_counter()
    store.upsert_many(items)
    elapsed = time.perf_counter() - started
    print(f"  collection size after:  {store.count()}")
    print(f"  embed + upsert took {elapsed:.2f}s ({elapsed * 1000 / max(1, len(items)):.1f}ms per doc)")


if __name__ == "__main__":
    main()
