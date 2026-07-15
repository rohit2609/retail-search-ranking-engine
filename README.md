# Retail Search Ranking Engine

Production-style retail search platform demonstrating lexical retrieval, semantic retrieval, hybrid ranking, query understanding, autocomplete, learning-to-rank, personalization, search analytics, monitoring, and API deployment.

The default implementation runs fully in memory so the project is executable on a laptop. Production adapters are documented for OpenSearch, vector databases, Prometheus, Grafana, Kubernetes, Cloud Run, Azure Container Apps, and AWS ECS.

## Capabilities

- Data ingestion from `CSV`, `Parquet`, `JSON`, and `JSONL`
- Automatic schema inference for product identifiers, title, description, brand, category, price, rating, reviews, inventory, popularity, clicks, and purchases
- Data quality reporting for missing values, duplicate SKUs, invalid prices, and catalog gaps
- Text normalization with HTML removal, Unicode normalization, tokenization, stopword removal, punctuation and emoji cleanup
- BM25 keyword search
- Dense retrieval with Sentence Transformers and a TF-IDF fallback for offline execution
- Hybrid BM25 plus dense retrieval with configurable weights and RRF support
- Query understanding: spell correction, synonym expansion, brand/category detection, intent, and attributes
- Autocomplete with prefix matching, product popularity, and recent-query boosts
- Learning-to-rank reranking using a scikit-learn GBDT fallback; LightGBM/XGBoost LambdaMART are listed as production extensions
- Personalized ranking features for preferred brands, categories, price sensitivity, device, location, and session context
- Search metrics: NDCG@10, MRR, MAP, Precision@K, Recall@K, Hit Rate, Coverage, Diversity, and latency
- Explainability fields in every ranked result
- FastAPI endpoints for search, autocomplete, semantic search, recommendations, health, and Prometheus metrics
- Docker, Docker Compose, Kubernetes, CI, and cloud deployment examples

## Repository Layout

```text
retail-search-ranking-engine/
├── notebooks/Retail_Search_Engine.ipynb
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── indexing/
│   ├── retrieval/
│   ├── ranking/
│   ├── embeddings/
│   ├── evaluation/
│   ├── api/
│   └── monitoring/
├── data/
├── models/
├── outputs/
├── configs/config.yaml
├── deployment/
├── docker/
├── tests/
├── README.md
├── requirements.txt
└── .gitignore
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python -m src.run_pipeline
```

If `./data/` is empty, the pipeline generates a deterministic demo catalog. Place your catalog files in `data/` to use real data.

## Run The API

```bash
PYTHONPATH=. uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"wireless earbuds","top_k":5,"user_context":{"preferred_brands":["Nexa"],"favorite_categories":["Electronics"]}}'
```

OpenAPI documentation is available at `/docs` when the API is running.

## Configuration

All major behavior is controlled by [configs/config.yaml](configs/config.yaml):

- `data.path`: catalog location
- `data.column_aliases`: schema inference aliases
- `index.bm25`: BM25 hyperparameters
- `embeddings.model_name`: Sentence Transformer model name such as `all-MiniLM`, `BGE`, `E5`, `GTE`, or Instructor models
- `vector_search.metric`: `cosine`, `inner_product`, or `l2`
- `retrieval.hybrid`: BM25 and dense weights
- `ranking.model_path`: saved LTR artifact path

## Notebook

The notebook [notebooks/Retail_Search_Engine.ipynb](notebooks/Retail_Search_Engine.ipynb) executes the full workflow:

1. Introduction to retail search and ranking
2. Data loading and validation
3. EDA dashboards
4. Text preprocessing and catalog cleaning
5. BM25, dense, vector, and hybrid retrieval
6. Query understanding, expansion, and autocomplete
7. Learning-to-rank and personalization
8. Evaluation, explainability, analytics, and monitoring
9. API, Docker, CI/CD, and deployment notes

## Production Architecture

See [docs_architecture.md](docs_architecture.md) for Mermaid diagrams covering retrieval, training, and API flows.

## Search API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/search` | Hybrid retrieval plus LTR reranking |
| `POST` | `/autocomplete` | Prefix and popularity-based suggestions |
| `POST` | `/semantic-search` | Semantic search endpoint alias |
| `POST` | `/recommend` | Personalized recommendation-style ranking |
| `GET` | `/metrics` | Prometheus metrics payload |
| `GET` | `/health` | Health check |

## Evaluation And Analytics

Pipeline outputs are written to `outputs/`:

- `data_quality_report.json`
- `evaluation_metrics.json`
- `catalog_dashboard.html`
- `clean_catalog.parquet`

Model artifacts are written to `models/`:

- `product_embeddings.npy`
- `ltr_model.joblib`

Synthetic relevance labels are used only for demonstration when no click or editorial labels are available. They are explicitly separated from a production training pipeline and should be replaced by search logs, judgments, purchases, and interleaving/A-B test data.

## Deployment

Local Docker:

```bash
docker compose up --build search-api
```

Optional observability:

```bash
docker compose --profile observability up --build
```

Kubernetes manifests live in `deployment/kubernetes/`. Cloud deployment examples are provided for Azure Container Apps, AWS ECS, and Google Cloud Run.

## Engineering Practices

The codebase uses modular package boundaries, type hints, configuration management, logging, exception handling, tests, reproducible demo data, Docker, CI, OpenAPI documentation, and Prometheus-compatible metrics. The default implementation is intentionally lightweight, while the architecture supports replacing local BM25/vector/ranking components with OpenSearch, FAISS/Qdrant/Milvus, LambdaMART, feature stores, Redis caching, JWT authentication, and OpenTelemetry tracing.

## Troubleshooting

- If Sentence Transformers cannot download a model, the engine automatically falls back to TF-IDF embeddings.
- If no files exist in `data/`, a deterministic demo catalog is generated.
- If `pyarrow` is missing, install it before writing Parquet outputs or change the artifact writer to CSV.
- If Docker builds are slow, remove optional heavyweight packages from `requirements.txt` for a minimal API image.

