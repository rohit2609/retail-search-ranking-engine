from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from src.preprocessing.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: list[str] = []
        self.doc_tokens: list[list[str]] = []
        self.term_freqs: list[Counter[str]] = []
        self.doc_freqs: dict[str, int] = {}
        self.avgdl = 0.0

    def fit(self, documents: list[str]) -> "BM25Index":
        self.documents = documents
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        df: dict[str, int] = defaultdict(int)
        for tokens in self.doc_tokens:
            for term in set(tokens):
                df[term] += 1
        self.doc_freqs = dict(df)
        self.avgdl = float(np.mean([len(tokens) for tokens in self.doc_tokens]) or 1.0)
        return self

    def _idf(self, term: str) -> float:
        n_docs = len(self.documents)
        df = self.doc_freqs.get(term, 0)
        return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

    def score(self, query: str) -> np.ndarray:
        query_terms = tokenize(query)
        scores = np.zeros(len(self.documents), dtype=float)
        for idx, freqs in enumerate(self.term_freqs):
            dl = len(self.doc_tokens[idx]) or 1
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += self._idf(term) * tf * (self.k1 + 1) / denom
            scores[idx] = score
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        scores = self.score(query)
        if len(scores) == 0:
            return []
        top = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top if scores[idx] > 0]

