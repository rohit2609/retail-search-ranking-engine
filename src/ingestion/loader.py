from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ingestion.demo_data import create_demo_catalog
from src.ingestion.schema import infer_schema, standardize_columns
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _read_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported data file: {path}")


def load_catalog(config: dict) -> pd.DataFrame:
    data_config = config["data"]
    data_path = Path(data_config["path"])
    data_path.mkdir(parents=True, exist_ok=True)
    suffixes = {f".{fmt}" for fmt in data_config.get("supported_formats", [])}
    files = sorted(path for path in data_path.glob("*") if path.suffix.lower() in suffixes)

    if not files:
        logger.warning("No catalog files found in %s; using deterministic demo catalog.", data_path)
        df = create_demo_catalog(
            rows=int(data_config.get("demo_rows", 250)),
            seed=int(config.get("project", {}).get("random_seed", 42)),
        )
    else:
        frames = [_read_file(path) for path in files]
        df = pd.concat(frames, ignore_index=True)

    mapping = infer_schema(df, data_config.get("column_aliases", {}))
    return standardize_columns(df, mapping)

