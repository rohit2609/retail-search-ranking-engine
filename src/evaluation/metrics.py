from __future__ import annotations

import numpy as np


def precision_at_k(relevance: list[int], k: int) -> float:
    rel = np.asarray(relevance[:k]) > 0
    return float(rel.mean()) if len(rel) else 0.0


def recall_at_k(relevance: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 0.0
    return float((np.asarray(relevance[:k]) > 0).sum() / total_relevant)


def hit_rate_at_k(relevance: list[int], k: int) -> float:
    return float((np.asarray(relevance[:k]) > 0).any())


def dcg_at_k(relevance: list[int], k: int) -> float:
    rel = np.asarray(relevance[:k], dtype=float)
    if len(rel) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(rel) + 2))
    return float(((2**rel - 1) / discounts).sum())


def ndcg_at_k(relevance: list[int], k: int) -> float:
    ideal = sorted(relevance, reverse=True)
    denom = dcg_at_k(ideal, k)
    return dcg_at_k(relevance, k) / denom if denom else 0.0


def mrr(relevance: list[int]) -> float:
    for idx, rel in enumerate(relevance, start=1):
        if rel > 0:
            return 1.0 / idx
    return 0.0


def average_precision(relevance: list[int], k: int | None = None) -> float:
    limit = k or len(relevance)
    hits = 0
    total = 0.0
    for idx, rel in enumerate(relevance[:limit], start=1):
        if rel > 0:
            hits += 1
            total += hits / idx
    return total / max(hits, 1)


def diversity(categories: list[str]) -> float:
    return len(set(categories)) / max(len(categories), 1)


def coverage(returned_ids: set[str], catalog_size: int) -> float:
    return len(returned_ids) / max(catalog_size, 1)

