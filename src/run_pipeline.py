from __future__ import annotations

import json
from pathlib import Path

from src.analytics.dashboard import generate_catalog_dashboard
from src.ingestion.quality import data_quality_report
from src.pipeline import build_default_engine


def main() -> None:
    engine = build_default_engine()
    Path("outputs").mkdir(exist_ok=True)
    quality = data_quality_report(engine.catalog)
    metrics = engine.evaluate()
    generate_catalog_dashboard(engine.catalog)
    engine.save_artifacts()
    print(json.dumps({"quality": quality, "metrics": metrics, "sample": engine.search("wireless earbuds", 5)}, indent=2))


if __name__ == "__main__":
    main()

