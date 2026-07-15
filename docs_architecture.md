# Architecture

## Retrieval And Ranking Flow

```mermaid
flowchart LR
    U[User Query] --> QU[Query Understanding]
    QU --> BM25[BM25 Lexical Retrieval]
    QU --> EMB[Embedding Model]
    EMB --> VS[Vector Search]
    BM25 --> HY[Hybrid Fusion]
    VS --> HY
    HY --> FE[Ranking Features]
    FE --> LTR[Learning-to-Rank]
    LTR --> P[Personalization]
    P --> R[Ranked Results]
    R --> A[Analytics Events]
    A --> M[Prometheus / Grafana]
```

## Offline Training

```mermaid
flowchart TD
    D[Catalog Files CSV / Parquet / JSON] --> I[Schema Inference]
    I --> Q[Data Quality Report]
    I --> C[Catalog Cleaning]
    C --> B[BM25 Index]
    C --> E[Dense Embeddings]
    E --> V[Vector Index]
    B --> F[Training Features]
    V --> F
    F --> L[LambdaMART / GBDT LTR]
    L --> O[Model Artifacts]
    F --> EV[Offline Metrics]
```

## API Surface

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI
    participant Engine
    participant Indexes
    Client->>FastAPI: POST /search
    FastAPI->>Engine: normalize and understand query
    Engine->>Indexes: BM25 + vector retrieval
    Indexes-->>Engine: candidates
    Engine->>Engine: LTR rerank and explain
    Engine-->>FastAPI: ranked JSON
    FastAPI-->>Client: results, scores, explanations
```

