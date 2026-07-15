from __future__ import annotations

import numpy as np


def minmax(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = np.array(list(scores.values()), dtype=float)
    low, high = float(values.min()), float(values.max())
    if high == low:
        return {idx: 1.0 for idx in scores}
    return {idx: (score - low) / (high - low) for idx, score in scores.items()}


def weighted_hybrid(
    bm25_results: list[tuple[int, float]],
    dense_results: list[tuple[int, float]],
    bm25_weight: float = 0.55,
    dense_weight: float = 0.45,
    top_k: int = 10,
) -> list[tuple[int, float, dict[str, float]]]:
    bm25 = minmax(dict(bm25_results))
    dense = minmax(dict(dense_results))
    candidates = set(bm25) | set(dense)
    scored = []
    for idx in candidates:
        components = {"bm25": bm25.get(idx, 0.0), "dense": dense.get(idx, 0.0)}
        score = bm25_weight * components["bm25"] + dense_weight * components["dense"]
        scored.append((idx, float(score), components))
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (idx, _) in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

