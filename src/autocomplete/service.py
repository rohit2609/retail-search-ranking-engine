from __future__ import annotations

from collections import Counter

import pandas as pd

from src.preprocessing.text import clean_text


class AutocompleteService:
    def __init__(self, catalog: pd.DataFrame) -> None:
        counter: Counter[str] = Counter()
        for _, row in catalog.iterrows():
            popularity = int(row.get("popularity", 1)) + 1
            phrases = [row["title"], row["brand"], row["category"], row.get("search_keywords", "")]
            for phrase in phrases:
                cleaned = clean_text(phrase, remove_stopwords=False)
                if cleaned:
                    counter[cleaned] += popularity
                for token in cleaned.split():
                    counter[token] += max(1, popularity // 5)
        self.terms = counter
        self.recent: Counter[str] = Counter()

    def record_query(self, query: str) -> None:
        cleaned = clean_text(query, remove_stopwords=False)
        if cleaned:
            self.recent[cleaned] += 1

    def suggest(self, prefix: str, limit: int = 10) -> list[dict]:
        cleaned = clean_text(prefix, remove_stopwords=False)
        candidates = []
        for term, count in self.terms.items():
            if term.startswith(cleaned):
                score = count + self.recent.get(term, 0) * 100
                candidates.append({"query": term, "score": int(score)})
        return sorted(candidates, key=lambda item: item["score"], reverse=True)[:limit]

