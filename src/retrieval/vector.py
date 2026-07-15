from __future__ import annotations

import numpy as np


class VectorIndex:
    def __init__(self, metric: str = "cosine") -> None:
        self.metric = metric
        self.embeddings: np.ndarray | None = None

    def fit(self, embeddings: np.ndarray) -> "VectorIndex":
        self.embeddings = np.asarray(embeddings, dtype="float32")
        return self

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        if self.embeddings is None:
            return []
        q = query_vector.reshape(1, -1).astype("float32")
        if self.metric in {"cosine", "inner_product"}:
            scores = (self.embeddings @ q.T).ravel()
        elif self.metric == "l2":
            scores = -np.linalg.norm(self.embeddings - q, axis=1)
        else:
            raise ValueError(f"Unsupported vector metric: {self.metric}")
        top = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top]

