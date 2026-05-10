from app import store

_SEED = [
    {"external_id": "yoga", "text": "yoga studio booking page with class signup"},
    {"external_id": "real-estate", "text": "real estate agent capturing leads from new listings"},
    {"external_id": "saas", "text": "B2B SaaS founder launching product, needs funnel"},
    {"external_id": "ecom", "text": "online store wants abandoned cart email sequence"},
    {"external_id": "fitness", "text": "personal trainer paid newsletter with content gating"},
]


def _seed():
    store.upsert_many(_SEED)


def test_yoga_query_top_match_is_yoga():
    _seed()
    hits = store.search("I run a yoga studio and need a signup page", top_k=1)
    assert hits[0]["external_id"] == "yoga"


def test_real_estate_query_top_match_is_real_estate():
    _seed()
    hits = store.search("real estate firm needs to capture inbound leads", top_k=1)
    assert hits[0]["external_id"] == "real-estate"


def test_off_topic_query_low_top_score():
    _seed()
    hits = store.search("what is the weather in tokyo today", top_k=1)
    assert hits[0]["score"] < 0.4


def test_topk_returns_descending_scores():
    _seed()
    hits = store.search("running a fitness business", top_k=5)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
