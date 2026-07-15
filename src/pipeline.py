from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.autocomplete.service import AutocompleteService
from src.embeddings.model import EmbeddingModel
from src.evaluation.metrics import average_precision, hit_rate_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k
from src.indexing.bm25 import BM25Index
from src.ingestion.loader import load_catalog
from src.ingestion.quality import data_quality_report
from src.preprocessing.catalog import clean_catalog
from src.query.understanding import QueryUnderstanding
from src.ranking.features import build_ranking_features, synthetic_relevance
from src.ranking.ltr import LearningToRankModel
from src.retrieval.hybrid import weighted_hybrid
from src.retrieval.vector import VectorIndex
from src.utils.config import load_config


class RetailSearchEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.catalog = pd.DataFrame()
        self.bm25 = BM25Index(**config["index"].get("bm25", {}))
        self.embedding_model = EmbeddingModel(
            config["embeddings"]["model_name"],
            normalize_embeddings=bool(config["embeddings"].get("normalize", True)),
        )
        self.vector_index = VectorIndex(metric=config["vector_search"].get("metric", "cosine"))
        self.query_understanding: QueryUnderstanding | None = None
        self.autocomplete: AutocompleteService | None = None
        self.ltr = LearningToRankModel()

    def build(self) -> "RetailSearchEngine":
        raw = load_catalog(self.config)
        self.catalog = clean_catalog(raw, self.config)
        docs = self.catalog["clean_text"].tolist()
        self.bm25.fit(docs)
        self.embedding_model.fit(docs)
        embeddings = self.embedding_model.encode(docs)
        self.vector_index.fit(embeddings)
        self.query_understanding = QueryUnderstanding(self.catalog)
        self.autocomplete = AutocompleteService(self.catalog)
        self._warm_train_ltr()
        return self

    def _warm_train_ltr(self) -> None:
        frames = []
        queries = self.catalog["category"].dropna().astype(str).unique().tolist()[:8]
        for query in queries:
            candidates = self.retrieve(query, top_k=30, rerank=False)
            frames.append(build_ranking_features(self.catalog, candidates))
        if frames:
            features = pd.concat(frames, ignore_index=True)
            self.ltr.fit(features, synthetic_relevance(features))

    def retrieve(self, query: str, top_k: int = 10, rerank: bool = True, user_context: dict | None = None) -> list:
        if self.query_understanding is None:
            raise RuntimeError("Search engine has not been built.")
        analysis = self.query_understanding.analyze(query)
        expanded_query = " ".join([analysis.corrected, *analysis.expansions])
        bm25_results = self.bm25.search(expanded_query, top_k=max(top_k * 3, 20))
        qvec = self.embedding_model.encode([expanded_query])[0]
        dense_results = self.vector_index.search(qvec, top_k=max(top_k * 3, 20))
        hybrid_cfg = self.config["retrieval"]["hybrid"]
        candidates = weighted_hybrid(
            bm25_results,
            dense_results,
            bm25_weight=float(hybrid_cfg.get("bm25_weight", 0.55)),
            dense_weight=float(hybrid_cfg.get("dense_weight", 0.45)),
            top_k=max(top_k * 2, 20),
        )
        if not rerank:
            return candidates[:top_k]
        features = build_ranking_features(self.catalog, candidates, user_context)
        scores = self.ltr.predict(features)
        features = features.assign(ltr_score=scores).sort_values("ltr_score", ascending=False).head(top_k)
        lookup = {idx: (hybrid, components) for idx, hybrid, components in candidates}
        return [(int(row.row_idx), float(row.ltr_score), lookup[int(row.row_idx)][1]) for row in features.itertuples()]

    def search(self, query: str, top_k: int = 10, user_context: dict | None = None) -> dict:
        start = time.perf_counter()
        if self.autocomplete:
            self.autocomplete.record_query(query)
        analysis = self.query_understanding.analyze(query) if self.query_understanding else None
        ranked = self.retrieve(query, top_k=top_k, user_context=user_context)
        results = []
        for idx, score, components in ranked:
            product = self.catalog.iloc[idx].to_dict()
            results.append(
                {
                    "product_id": product["product_id"],
                    "title": product["title"],
                    "brand": product["brand"],
                    "category": product["category"],
                    "price": float(product["price"]),
                    "rating": float(product["rating"]),
                    "score": score,
                    "explanation": {
                        "retrieval_source": "hybrid_bm25_dense_ltr",
                        "bm25_score": components.get("bm25", 0.0),
                        "dense_score": components.get("dense", 0.0),
                        "ranking_model": "GradientBoostingRegressor fallback; replace with LambdaMART for production labels",
                    },
                }
            )
        return {
            "query": query,
            "analysis": analysis.__dict__ if analysis else {},
            "result_count": len(results),
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "results": results,
        }

    def suggest(self, prefix: str, limit: int = 10) -> list[dict]:
        if not self.autocomplete:
            return []
        return self.autocomplete.suggest(prefix, limit)

    def evaluate(self, queries: list[str] | None = None, k: int = 10) -> dict:
        queries = queries or self.catalog["category"].dropna().astype(str).unique().tolist()[:10]
        rows = []
        returned_ids: set[str] = set()
        for query in queries:
            response = self.search(query, top_k=k)
            relevance = [1 if query.lower() in item["category"].lower() else 0 for item in response["results"]]
            returned_ids.update(item["product_id"] for item in response["results"])
            rows.append(
                {
                    "query": query,
                    "ndcg@10": ndcg_at_k(relevance, k),
                    "mrr": mrr(relevance),
                    "map": average_precision(relevance, k),
                    "precision@10": precision_at_k(relevance, k),
                    "recall@10": recall_at_k(relevance, total_relevant=max(sum(relevance), 1), k=k),
                    "hit_rate@10": hit_rate_at_k(relevance, k),
                    "latency_ms": response["latency_ms"],
                }
            )
        frame = pd.DataFrame(rows)
        metrics = frame.drop(columns=["query"]).mean(numeric_only=True).to_dict()
        metrics["coverage"] = len(returned_ids) / max(len(self.catalog), 1)
        return {key: float(value) for key, value in metrics.items()}

    def save_artifacts(self) -> None:
        Path("outputs").mkdir(exist_ok=True)
        Path("models").mkdir(exist_ok=True)
        try:
            self.catalog.to_parquet("outputs/clean_catalog.parquet", index=False)
        except Exception:
            self.catalog.to_csv("outputs/clean_catalog.csv", index=False)
        np.save("models/product_embeddings.npy", self.vector_index.embeddings)
        self.ltr.save(self.config["ranking"]["model_path"])
        Path("outputs/data_quality_report.json").write_text(
            json.dumps(data_quality_report(self.catalog), indent=2),
            encoding="utf-8",
        )
        Path("outputs/evaluation_metrics.json").write_text(
            json.dumps(self.evaluate(), indent=2),
            encoding="utf-8",
        )


def build_default_engine(config_path: str = "configs/config.yaml") -> RetailSearchEngine:
    return RetailSearchEngine(load_config(config_path)).build()
