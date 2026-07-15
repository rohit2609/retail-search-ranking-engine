from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px


def generate_catalog_dashboard(catalog: pd.DataFrame, output_path: str | Path = "outputs/catalog_dashboard.html") -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figures = [
        px.histogram(catalog, x="category", title="Category Distribution"),
        px.histogram(catalog, x="brand", title="Brand Distribution"),
        px.histogram(catalog, x="price", title="Price Distribution"),
        px.histogram(catalog.assign(title_len=catalog["title"].str.len()), x="title_len", title="Product Title Length"),
        px.histogram(catalog, x="inventory", title="Inventory Distribution"),
    ]
    html = "\n".join(fig.to_html(full_html=False, include_plotlyjs="cdn") for fig in figures)
    output.write_text(f"<html><body><h1>Retail Search Catalog Dashboard</h1>{html}</body></html>", encoding="utf-8")
    return output


def search_analytics_report(events: pd.DataFrame) -> dict:
    if events.empty:
        return {
            "top_queries": {},
            "zero_result_queries": [],
            "search_ctr": 0.0,
            "conversion_rate": 0.0,
            "latency_p95_ms": 0.0,
        }
    return {
        "top_queries": events["query"].value_counts().head(20).to_dict(),
        "zero_result_queries": events.loc[events["result_count"] == 0, "query"].value_counts().head(20).index.tolist(),
        "search_ctr": float(events["clicked"].mean()) if "clicked" in events else 0.0,
        "conversion_rate": float(events["converted"].mean()) if "converted" in events else 0.0,
        "latency_p95_ms": float(events["latency_ms"].quantile(0.95)) if "latency_ms" in events else 0.0,
    }

