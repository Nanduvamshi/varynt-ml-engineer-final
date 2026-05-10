import json
from pathlib import Path

from app import store

_ROOT = Path(__file__).resolve().parent.parent


def _load_corpus():
    with (_ROOT / "samples" / "corpus.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_eval_set():
    with (_ROOT / "samples" / "eval_set.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def test_precision_at_1_threshold():
    store.upsert_many(_load_corpus())
    pairs = _load_eval_set()
    correct = 0
    for pair in pairs:
        hits = store.search(pair["query"], top_k=1)
        if hits and hits[0]["external_id"] == pair["expected_id"]:
            correct += 1
    p_at_1 = correct / len(pairs)
    assert p_at_1 >= 0.7, f"precision@1={p_at_1:.2%} below 0.7 threshold"


def test_precision_at_3_threshold():
    store.upsert_many(_load_corpus())
    pairs = _load_eval_set()
    correct = 0
    for pair in pairs:
        hits = store.search(pair["query"], top_k=3)
        if any(h["external_id"] == pair["expected_id"] for h in hits):
            correct += 1
    p_at_3 = correct / len(pairs)
    assert p_at_3 >= 0.85, f"precision@3={p_at_3:.2%} below 0.85 threshold"
