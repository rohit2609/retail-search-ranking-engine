from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from src.ranking.features import FEATURE_COLUMNS, synthetic_relevance


class LearningToRankModel:
    def __init__(self) -> None:
        self.model = GradientBoostingRegressor(random_state=42)
        self.is_fitted = False

    def fit(self, feature_frame: pd.DataFrame, labels: np.ndarray | None = None) -> "LearningToRankModel":
        if feature_frame.empty:
            return self
        y = labels if labels is not None else synthetic_relevance(feature_frame)
        self.model.fit(feature_frame[FEATURE_COLUMNS], y)
        self.is_fitted = True
        return self

    def predict(self, feature_frame: pd.DataFrame) -> np.ndarray:
        if feature_frame.empty:
            return np.array([])
        if not self.is_fitted:
            return feature_frame["hybrid_score"].to_numpy()
        return self.model.predict(feature_frame[FEATURE_COLUMNS])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "is_fitted": self.is_fitted}, path)

    @classmethod
    def load(cls, path: str | Path) -> "LearningToRankModel":
        payload = joblib.load(path)
        instance = cls()
        instance.model = payload["model"]
        instance.is_fitted = payload["is_fitted"]
        return instance

