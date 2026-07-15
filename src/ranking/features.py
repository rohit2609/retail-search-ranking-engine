from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.personalization.features import personalization_score


FEATURE_COLUMNS = [
    "bm25_score",
    "dense_score",
    "hybrid_score",
    "rating",
    "review_count_log",
    "inventory_log",
    "price",
    "popularity_log",
    "ctr",
    "conversion_rate",
    "personalization_score",
]


def build_ranking_features(
    catalog: pd.DataFrame,
    candidates: list[tuple[int, float, dict[str, float]]],
    user_context: dict[str, Any] | None = None,
) -> pd.DataFrame:
    rows = []
    for idx, hybrid_score, components in candidates:
        product = catalog.iloc[idx]
        clicks = float(product.get("click_data", 0.0))
        purchases = float(product.get("purchase_data", 0.0))
        popularity = float(product.get("popularity", 0.0))
        rows.append(
            {
                "row_idx": idx,
                "product_id": product["product_id"],
                "bm25_score": components.get("bm25", 0.0),
                "dense_score": components.get("dense", 0.0),
                "hybrid_score": hybrid_score,
                "rating": float(product.get("rating", 0.0)),
                "review_count_log": float(np.log1p(product.get("review_count", 0.0))),
                "inventory_log": float(np.log1p(product.get("inventory", 0.0))),
                "price": float(product.get("price", 0.0)),
                "popularity_log": float(np.log1p(popularity)),
                "ctr": clicks / max(popularity, 1.0),
                "conversion_rate": purchases / max(clicks, 1.0),
                "personalization_score": personalization_score(product, user_context),
            }
        )
    return pd.DataFrame(rows)


def synthetic_relevance(features: pd.DataFrame) -> np.ndarray:
    score = (
        2.5 * features["hybrid_score"]
        + 0.2 * features["rating"]
        + 0.15 * features["popularity_log"]
        + 0.5 * features["conversion_rate"]
        + 0.3 * features["personalization_score"]
    )
    q = np.quantile(score, [0.33, 0.66]) if len(score) else [0, 0]
    return np.digitize(score, bins=q).astype(int)

