from __future__ import annotations

from typing import Any

import pandas as pd


def personalization_score(product: pd.Series, user_context: dict[str, Any] | None = None) -> float:
    if not user_context:
        return 0.0
    score = 0.0
    preferred_brands = {str(v).lower() for v in user_context.get("preferred_brands", [])}
    favorite_categories = {str(v).lower() for v in user_context.get("favorite_categories", [])}
    if str(product.get("brand", "")).lower() in preferred_brands:
        score += 1.0
    if str(product.get("category", "")).lower() in favorite_categories:
        score += 1.0
    price_sensitivity = float(user_context.get("price_sensitivity", 0.0) or 0.0)
    if price_sensitivity:
        score += max(0.0, 1.0 - float(product.get("price", 0.0)) / 300.0) * price_sensitivity
    return float(score)

