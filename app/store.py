from __future__ import annotations

import time
import uuid
from functools import lru_cache
from typing import Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from app import config

_client: Optional[QdrantClient] = None
_VECTOR_DIM = 384


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(config.EMBEDDING_MODEL)


def _encode(texts: list[str]) -> np.ndarray:
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def _to_point_id(external_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, external_id))


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        if config.QDRANT_PATH == ":memory:":
            _client = QdrantClient(":memory:")
        else:
            _client = QdrantClient(path=config.QDRANT_PATH)
        _ensure_collection(_client)
    return _client


def _ensure_collection(client: QdrantClient) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if config.COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=VectorParams(size=_VECTOR_DIM, distance=Distance.COSINE),
        )


def reset() -> None:
    global _client
    if _client is None:
        get_client()
    try:
        _client.delete_collection(collection_name=config.COLLECTION_NAME)
    except Exception:
        pass
    _client.create_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config=VectorParams(size=_VECTOR_DIM, distance=Distance.COSINE),
    )


def upsert(external_id: str, text: str, metadata: Optional[dict] = None) -> None:
    vector = _encode([text])[0].tolist()
    get_client().upsert(
        collection_name=config.COLLECTION_NAME,
        points=[
            PointStruct(
                id=_to_point_id(external_id),
                vector=vector,
                payload={"external_id": external_id, "text": text, "metadata": metadata or {}},
            )
        ],
    )


def upsert_many(items: list[dict]) -> int:
    if not items:
        return 0
    texts = [i["text"] for i in items]
    vectors = _encode(texts)
    points = [
        PointStruct(
            id=_to_point_id(item["external_id"]),
            vector=vectors[idx].tolist(),
            payload={
                "external_id": item["external_id"],
                "text": item["text"],
                "metadata": item.get("metadata") or {},
            },
        )
        for idx, item in enumerate(items)
    ]
    get_client().upsert(collection_name=config.COLLECTION_NAME, points=points)
    return len(items)


def get(external_id: str) -> Optional[dict]:
    res = get_client().retrieve(
        collection_name=config.COLLECTION_NAME,
        ids=[_to_point_id(external_id)],
        with_payload=True,
    )
    if not res:
        return None
    p = res[0]
    return {
        "external_id": p.payload.get("external_id"),
        "text": p.payload.get("text"),
        "metadata": p.payload.get("metadata") or {},
    }


def delete(external_id: str) -> bool:
    if get(external_id) is None:
        return False
    get_client().delete(
        collection_name=config.COLLECTION_NAME,
        points_selector=[_to_point_id(external_id)],
    )
    return True


def search(query: str, top_k: int = 5) -> list[dict]:
    if not query or not query.strip():
        return []
    qvec = _encode([query])[0].tolist()
    res = get_client().search(
        collection_name=config.COLLECTION_NAME,
        query_vector=qvec,
        limit=top_k,
        with_payload=True,
    )
    hits = []
    for p in res:
        hits.append(
            {
                "external_id": p.payload.get("external_id"),
                "text": p.payload.get("text"),
                "score": max(0.0, min(1.0, float(p.score))),
                "metadata": p.payload.get("metadata") or {},
            }
        )
    return hits


def count() -> int:
    info = get_client().get_collection(collection_name=config.COLLECTION_NAME)
    return info.points_count or 0


def sample_external_ids(n: int = 5) -> list[str]:
    res, _ = get_client().scroll(
        collection_name=config.COLLECTION_NAME,
        limit=n,
        with_payload=True,
    )
    return [p.payload.get("external_id") for p in res]


def search_with_latency(query: str, top_k: int = 5) -> tuple[list[dict], int]:
    started = time.perf_counter()
    hits = search(query, top_k=top_k)
    return hits, int((time.perf_counter() - started) * 1000)
