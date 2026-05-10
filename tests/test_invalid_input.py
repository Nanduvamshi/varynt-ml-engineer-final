from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_search_empty_query_returns_400():
    r = client.post("/search", json={"query": "", "top_k": 3})
    assert r.status_code in (400, 422)


def test_search_whitespace_query_returns_400():
    r = client.post("/search", json={"query": "   ", "top_k": 3})
    assert r.status_code in (400, 422)


def test_index_empty_text_returns_400():
    r = client.post("/index", json={"external_id": "x-1", "text": ""})
    assert r.status_code in (400, 422)


def test_index_whitespace_text_returns_400():
    r = client.post("/index", json={"external_id": "x-2", "text": "   "})
    assert r.status_code in (400, 422)


def test_delete_nonexistent_returns_404():
    r = client.delete("/index/nope-does-not-exist-xyz")
    assert r.status_code == 404


def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
