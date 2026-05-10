from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import router
from app.store import get_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_client()
    yield


app = FastAPI(
    title="VARYNT ML Engineer Final — Mini ML System",
    description="A minimal embeddings + retrieval service for KeaBuilder. Accepts text inputs, embeds with sentence-transformers, stores in Qdrant with HNSW + cosine, and returns top-k similar documents.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
def root() -> dict:
    return {
        "service": "varynt-ml-engineer-final",
        "endpoints": [
            "POST /index",
            "POST /index/bulk",
            "POST /search",
            "DELETE /index/{external_id}",
            "GET /stats",
            "GET /health",
        ],
    }
