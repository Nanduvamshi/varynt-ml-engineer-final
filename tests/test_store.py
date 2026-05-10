from app import store


def test_upsert_and_get_roundtrip():
    store.upsert("doc-1", "yoga studio class booking page")
    result = store.get("doc-1")
    assert result is not None
    assert result["external_id"] == "doc-1"
    assert "yoga" in result["text"]


def test_upsert_many_increases_count():
    items = [
        {"external_id": f"bulk-{i}", "text": f"text number {i} for testing"}
        for i in range(5)
    ]
    n = store.upsert_many(items)
    assert n == 5
    assert store.count() >= 5


def test_upsert_overwrites_same_external_id():
    store.upsert("doc-2", "first version of the text")
    store.upsert("doc-2", "second version of the text")
    result = store.get("doc-2")
    assert "second" in result["text"]


def test_delete_existing_returns_true():
    store.upsert("doc-3", "to be deleted")
    assert store.delete("doc-3") is True
    assert store.get("doc-3") is None


def test_delete_nonexistent_returns_false():
    assert store.delete("does-not-exist") is False


def test_search_returns_self_match_at_top():
    store.upsert("doc-4", "yoga studio class signup with email automation")
    store.upsert("doc-5", "real estate agent capturing leads")
    hits = store.search("yoga studio class signup with email automation", top_k=2)
    assert len(hits) == 2
    assert hits[0]["external_id"] == "doc-4"
    assert hits[0]["score"] > 0.9


def test_search_empty_query_returns_empty_list():
    store.upsert("doc-6", "anything")
    assert store.search("", top_k=3) == []
    assert store.search("   ", top_k=3) == []


def test_count_starts_at_zero_after_reset():
    store.reset()
    assert store.count() == 0
