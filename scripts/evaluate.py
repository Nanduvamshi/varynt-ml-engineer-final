from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
sys.path.insert(0, str(ROOT))

from app import config, store


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
    return s[k]


def _rank_of(expected_id: str, hits: list[dict]) -> int | None:
    for idx, h in enumerate(hits):
        if h["external_id"] == expected_id:
            return idx + 1
    return None


def main() -> None:
    eval_path = SAMPLES / "eval_set.json"
    with eval_path.open("r", encoding="utf-8") as f:
        pairs = json.load(f)

    print(f"Running evaluation on {len(pairs)} (query, expected_id) pairs")
    print(f"  collection size: {store.count()}")
    print()

    p_at_1 = 0
    p_at_3 = 0
    rr_total = 0.0
    latencies: list[int] = []
    misses: list[dict] = []

    for pair in pairs:
        query = pair["query"]
        expected_id = pair["expected_id"]
        started = time.perf_counter()
        hits = store.search(query, top_k=5)
        latency_ms = int((time.perf_counter() - started) * 1000)
        latencies.append(latency_ms)
        rank = _rank_of(expected_id, hits)
        if rank == 1:
            p_at_1 += 1
        if rank is not None and rank <= 3:
            p_at_3 += 1
        rr_total += (1.0 / rank) if rank is not None else 0.0
        if rank != 1:
            misses.append(
                {
                    "query": query,
                    "expected_id": expected_id,
                    "rank": rank,
                    "actual_top": hits[0]["external_id"] if hits else None,
                    "actual_top_score": round(hits[0]["score"], 4) if hits else 0.0,
                }
            )

    n = len(pairs)
    metrics = {
        "model": config.EMBEDDING_MODEL,
        "collection": config.COLLECTION_NAME,
        "n_queries": n,
        "precision_at_1": round(p_at_1 / n, 4),
        "precision_at_3": round(p_at_3 / n, 4),
        "mrr": round(rr_total / n, 4),
        "latency_ms_p50": _percentile(latencies, 50),
        "latency_ms_p95": _percentile(latencies, 95),
        "latency_ms_max": max(latencies) if latencies else 0,
        "misses": misses,
    }

    out_path = SAMPLES / "eval_metrics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"precision@1   = {metrics['precision_at_1']:.2%}  ({p_at_1}/{n})")
    print(f"precision@3   = {metrics['precision_at_3']:.2%}  ({p_at_3}/{n})")
    print(f"MRR           = {metrics['mrr']:.4f}")
    print(f"latency p50   = {metrics['latency_ms_p50']} ms")
    print(f"latency p95   = {metrics['latency_ms_p95']} ms")
    print(f"latency max   = {metrics['latency_ms_max']} ms")
    if misses:
        print(f"\n{len(misses)} miss(es): {[m['query'] for m in misses]}")
    print(f"\nwrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
