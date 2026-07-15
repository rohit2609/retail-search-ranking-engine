from __future__ import annotations

from dataclasses import dataclass
from difflib import get_close_matches

import pandas as pd

from src.preprocessing.text import clean_text


@dataclass
class QueryAnalysis:
    original: str
    normalized: str
    corrected: str
    expansions: list[str]
    detected_brand: str | None
    detected_category: str | None
    intent: str
    attributes: dict[str, str]


class QueryUnderstanding:
    def __init__(self, catalog: pd.DataFrame) -> None:
        self.brands = sorted({str(v).lower() for v in catalog["brand"].dropna().unique()})
        self.categories = sorted({str(v).lower() for v in catalog["category"].dropna().unique()})
        vocab = set()
        for text in catalog["clean_text"].head(5000):
            vocab.update(str(text).split())
        self.vocab = sorted(vocab)
        self.synonyms = {
            "tv": ["television", "smart tv"],
            "laptop": ["notebook", "computer"],
            "phone": ["mobile", "smartphone"],
            "shoes": ["sneakers", "trainers"],
            "spf": ["sunscreen", "sun block"],
            "usb": ["charger", "cable"],
        }

    def analyze(self, query: str) -> QueryAnalysis:
        normalized = clean_text(query, remove_stopwords=False)
        corrected_terms = []
        for term in normalized.split():
            matches = get_close_matches(term, self.vocab, n=1, cutoff=0.84)
            corrected_terms.append(matches[0] if matches else term)
        corrected = " ".join(corrected_terms)
        expansions = []
        for term in corrected.split():
            expansions.extend(self.synonyms.get(term, []))
        detected_brand = next((brand for brand in self.brands if brand in corrected), None)
        detected_category = next((cat for cat in self.categories if cat in corrected), None)
        intent = "browse" if detected_category else "product_search"
        attributes = {}
        if any(token in corrected for token in ["cheap", "budget", "low price"]):
            attributes["price_intent"] = "value"
        if any(token in corrected for token in ["best", "top", "premium"]):
            attributes["quality_intent"] = "premium"
        return QueryAnalysis(query, normalized, corrected, sorted(set(expansions)), detected_brand, detected_category, intent, attributes)

