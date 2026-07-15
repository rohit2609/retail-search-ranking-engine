from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class CatalogSchema:
    product_id: str = "product_id"
    title: str = "title"
    description: str = "description"
    brand: str = "brand"
    category: str = "category"
    price: str = "price"
    rating: str = "rating"
    review_count: str = "review_count"
    inventory: str = "inventory"
    popularity: str = "popularity"
    search_keywords: str = "search_keywords"
    click_data: str = "clicks"
    purchase_data: str = "purchases"


def infer_schema(df: pd.DataFrame, aliases: dict[str, list[str]]) -> dict[str, str | None]:
    normalized = {col.lower().strip(): col for col in df.columns}
    mapping: dict[str, str | None] = {}
    for canonical, candidates in aliases.items():
        match = None
        for candidate in [canonical, *candidates]:
            if candidate.lower() in normalized:
                match = normalized[candidate.lower()]
                break
        mapping[canonical] = match
    return mapping


def standardize_columns(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    rename = {source: canonical for canonical, source in mapping.items() if source}
    out = df.rename(columns=rename).copy()
    defaults: dict[str, Any] = {
        "product_id": [f"ROW-{i + 1:06d}" for i in range(len(out))],
        "title": "",
        "description": "",
        "brand": "Unknown",
        "category": "Uncategorized",
        "price": 0.0,
        "rating": 0.0,
        "review_count": 0,
        "inventory": 0,
        "popularity": 0,
        "search_keywords": "",
        "click_data": 0,
        "purchase_data": 0,
    }
    for column, default in defaults.items():
        if column not in out.columns:
            out[column] = default
    return out[list(defaults)]

