from src.evaluation.metrics import hit_rate_at_k, mrr, ndcg_at_k, precision_at_k


def test_ranking_metrics() -> None:
    relevance = [0, 1, 0, 1]
    assert precision_at_k(relevance, 2) == 0.5
    assert hit_rate_at_k(relevance, 1) == 0.0
    assert hit_rate_at_k(relevance, 2) == 1.0
    assert mrr(relevance) == 0.5
    assert 0.0 <= ndcg_at_k(relevance, 4) <= 1.0

