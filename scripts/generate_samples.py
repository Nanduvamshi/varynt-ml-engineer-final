from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
sys.path.insert(0, str(ROOT))

from app import config, store


def write(name: str, payload: dict) -> None:
    p = SAMPLES / name
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"  wrote {p.relative_to(ROOT)}")


def run_query(query: str, top_k: int = 3) -> dict:
    hits, latency_ms = store.search_with_latency(query, top_k=top_k)
    return {
        "query": query,
        "model": config.EMBEDDING_MODEL,
        "top_score": hits[0]["score"] if hits else 0.0,
        "latency_ms": latency_ms,
        "hits": hits,
    }


def main() -> None:
    print(f"Writing search samples to {SAMPLES}")
    print(f"  collection size: {store.count()}")
    print()

    cases = {
        "search_real_estate.json": "I run a real estate firm and need lead capture funnels",
        "search_yoga.json": "looking for a class signup page for my yoga business",
        "search_saas_launch.json": "we need a launch funnel for our SaaS product",
        "search_off_topic.json": "what is the weather in tokyo today",
    }
    for filename, query in cases.items():
        write(filename, run_query(query, top_k=3))

    print()
    print("done.")


if __name__ == "__main__":
    main()
