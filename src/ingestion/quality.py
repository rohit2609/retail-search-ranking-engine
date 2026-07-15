from __future__ import annotations

import pandas as pd


def data_quality_report(df: pd.DataFrame) -> dict:
    report = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_values": df.isna().sum().astype(int).to_dict(),
        "duplicate_products": int(df.duplicated("product_id").sum()) if "product_id" in df else 0,
        "missing_titles": int((df["title"].fillna("").astype(str).str.strip() == "").sum()),
        "missing_descriptions": int((df["description"].fillna("").astype(str).str.strip() == "").sum()),
        "invalid_categories": int((df["category"].fillna("").astype(str).str.strip() == "").sum()),
        "invalid_prices": int(pd.to_numeric(df["price"], errors="coerce").lt(0).sum()),
        "duplicate_skus": int(df.duplicated("product_id").sum()) if "product_id" in df else 0,
    }
    return report

