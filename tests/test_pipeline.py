from src.pipeline import RetailSearchEngine
from src.utils.config import load_config


def test_engine_builds_and_searches() -> None:
    config = load_config("configs/config.yaml")
    config["data"]["demo_rows"] = 60
    engine = RetailSearchEngine(config).build()
    response = engine.search("wireless earbuds", top_k=5)
    assert response["result_count"] > 0
    assert "analysis" in response
    assert response["results"][0]["explanation"]["retrieval_source"] == "hybrid_bm25_dense_ltr"

