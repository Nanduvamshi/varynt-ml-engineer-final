from __future__ import annotations

import hashlib
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app import config, store
from app.observability import log_error, log_event

router = APIRouter()


class IndexItem(BaseModel):
    external_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=8000)
    metadata: Optional[dict] = None


class IndexResponse(BaseModel):
    external_id: str
    embedded: bool = True
    model: str = config.EMBEDDING_MODEL


class BulkIndexResponse(BaseModel):
    count: int
    model: str = config.EMBEDDING_MODEL
    latency_ms: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)


class SearchHit(BaseModel):
    external_id: str
    text: str
    score: float
    metadata: dict = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    top_score: float
    hits: list[SearchHit]
    model: str = config.EMBEDDING_MODEL
    latency_ms: int


class StatsResponse(BaseModel):
    count: int
    model: str = config.EMBEDDING_MODEL
    collection_name: str = config.COLLECTION_NAME
    sample_external_ids: list[str]


def _query_hash(query: str) -> str:
    return hashlib.sha1(query.encode("utf-8")).hexdigest()[:8]


def _validate_text(text: str, field: str) -> str:
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail=f"{field} must not be empty or whitespace")
    return text


@router.post("/index", response_model=IndexResponse, status_code=201)
def index_endpoint(item: IndexItem) -> IndexResponse:
    _validate_text(item.text, "text")
    try:
        store.upsert(item.external_id, item.text, item.metadata)
    except Exception as e:
        log_error({"event": "index.error", "external_id": item.external_id, "error_class": type(e).__name__})
        raise HTTPException(status_code=503, detail=f"Index temporarily unavailable: {e}", headers={"Retry-After": "5"})
    log_event(
        {
            "event": "index.success",
            "external_id": item.external_id,
            "model": config.EMBEDDING_MODEL,
        }
    )
    return IndexResponse(external_id=item.external_id)


@router.post("/index/bulk", response_model=BulkIndexResponse, status_code=201)
def bulk_index_endpoint(items: list[IndexItem]) -> BulkIndexResponse:
    if not items:
        raise HTTPException(status_code=400, detail="items must not be empty")
    for it in items:
        _validate_text(it.text, "text")
    started = time.perf_counter()
    try:
        n = store.upsert_many([it.model_dump() for it in items])
    except Exception as e:
        log_error({"event": "index.bulk.error", "error_class": type(e).__name__})
        raise HTTPException(status_code=503, detail=f"Bulk index failed: {e}", headers={"Retry-After": "5"})
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log_event(
        {
            "event": "index.bulk.success",
            "count": n,
            "latency_ms": elapsed_ms,
            "model": config.EMBEDDING_MODEL,
        }
    )
    return BulkIndexResponse(count=n, latency_ms=elapsed_ms)


@router.post("/search", response_model=SearchResponse)
def search_endpoint(req: SearchRequest) -> SearchResponse:
    _validate_text(req.query, "query")
    try:
        hits, elapsed_ms = store.search_with_latency(req.query, top_k=req.top_k)
    except Exception as e:
        log_error({"event": "search.error", "error_class": type(e).__name__})
        raise HTTPException(status_code=503, detail=f"Search temporarily unavailable: {e}", headers={"Retry-After": "5"})
    top_score = hits[0]["score"] if hits else 0.0
    log_event(
        {
            "event": "search.success",
            "query_hash": _query_hash(req.query),
            "top_k": req.top_k,
            "result_count": len(hits),
            "top_score": round(top_score, 4),
            "latency_ms": elapsed_ms,
            "model": config.EMBEDDING_MODEL,
        }
    )
    return SearchResponse(
        query=req.query,
        top_score=top_score,
        hits=[SearchHit(**h) for h in hits],
        latency_ms=elapsed_ms,
    )


@router.delete("/index/{external_id}", status_code=204)
def delete_endpoint(external_id: str) -> Response:
    deleted = store.delete(external_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"external_id '{external_id}' not found")
    log_event({"event": "delete.success", "external_id": external_id})
    return Response(status_code=204)


@router.get("/stats", response_model=StatsResponse)
def stats_endpoint() -> StatsResponse:
    return StatsResponse(
        count=store.count(),
        sample_external_ids=store.sample_external_ids(5),
    )


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}
