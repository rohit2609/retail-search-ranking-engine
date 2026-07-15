from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.monitoring.metrics import metrics_payload
from src.pipeline import build_default_engine


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=100)
    user_context: dict[str, Any] | None = None


class AutocompleteRequest(BaseModel):
    prefix: str
    limit: int = Field(default=10, ge=1, le=25)


class RecommendRequest(BaseModel):
    user_context: dict[str, Any] | None = None
    top_k: int = Field(default=10, ge=1, le=100)


@lru_cache(maxsize=1)
def get_engine():
    return build_default_engine()


app = FastAPI(
    title="Retail Search Ranking Engine",
    description="Hybrid retail search API with BM25, dense retrieval, LTR, autocomplete, and monitoring.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search")
def search(request: SearchRequest) -> dict:
    return get_engine().search(request.query, request.top_k, request.user_context)


@app.post("/semantic-search")
def semantic_search(request: SearchRequest) -> dict:
    return get_engine().search(request.query, request.top_k, request.user_context)


@app.post("/autocomplete")
def autocomplete(request: AutocompleteRequest) -> dict:
    return {"suggestions": get_engine().suggest(request.prefix, request.limit)}


@app.post("/recommend")
def recommend(request: RecommendRequest) -> dict:
    query = "popular products"
    return get_engine().search(query, request.top_k, request.user_context)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=metrics_payload(), media_type="text/plain")

