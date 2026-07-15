# Google Cloud Run

```bash
gcloud builds submit --tag gcr.io/$PROJECT_ID/retail-search-ranking-engine
gcloud run deploy retail-search-ranking-engine \
  --image gcr.io/$PROJECT_ID/retail-search-ranking-engine \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

