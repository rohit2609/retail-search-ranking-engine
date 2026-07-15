from __future__ import annotations

import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class EmbeddingModel:
    """SentenceTransformer adapter with a TF-IDF fallback for offline execution."""

    def __init__(self, model_name: str, normalize_embeddings: bool = True) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.backend = "tfidf"
        self.model = None
        self.vectorizer: TfidfVectorizer | None = None
        try:
            if os.getenv("RETAIL_SEARCH_USE_SENTENCE_TRANSFORMERS", "0") != "1":
                raise RuntimeError("Sentence Transformers disabled for deterministic offline execution.")

            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.backend = "sentence-transformers"
        except Exception:
            self.vectorizer = TfidfVectorizer(max_features=4096, ngram_range=(1, 2))

    def fit(self, documents: list[str]) -> "EmbeddingModel":
        if self.backend == "tfidf" and self.vectorizer is not None:
            self.vectorizer.fit(documents)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "sentence-transformers" and self.model is not None:
            vectors = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        elif self.vectorizer is not None:
            vectors = self.vectorizer.transform(texts).astype("float32").toarray()
        else:  # pragma: no cover
            raise RuntimeError("No embedding backend available.")
        if self.normalize_embeddings:
            vectors = normalize(vectors)
        return np.asarray(vectors, dtype="float32")
