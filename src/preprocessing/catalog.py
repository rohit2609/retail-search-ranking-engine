from __future__ import annotations

import pandas as pd

from src.preprocessing.text import clean_text


def clean_catalog(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    out = df.copy()
    text_cfg = config.get("preprocessing", {})
    out["brand"] = out["brand"].fillna("Unknown").astype(str).str.strip().str.title()
    out["category"] = out["category"].fillna("Uncategorized").astype(str).str.strip().str.title()
    out["title"] = out["title"].fillna("").astype(str).str.strip()
    out["description"] = out["description"].fillna("").astype(str).str.strip()
    for numeric in ["price", "rating", "review_count", "inventory", "popularity", "click_data", "purchase_data"]:
        out[numeric] = pd.to_numeric(out[numeric], errors="coerce").fillna(0)
    out["price"] = out["price"].clip(lower=0)
    out["canonical_text"] = (
        out["title"].astype(str)
        + " "
        + out["brand"].astype(str)
        + " "
        + out["category"].astype(str)
        + " "
        + out["description"].astype(str)
        + " "
        + out["search_keywords"].fillna("").astype(str)
    )
    out["clean_text"] = out["canonical_text"].map(
        lambda text: clean_text(
            text,
            remove_stopwords=bool(text_cfg.get("remove_stopwords", True)),
            min_token_length=int(text_cfg.get("min_token_length", 2)),
        )
    )
    out = out.drop_duplicates(subset=["product_id"], keep="first").reset_index(drop=True)
    return out

