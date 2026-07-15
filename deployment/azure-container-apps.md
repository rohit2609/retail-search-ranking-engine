# Azure Container Apps

```bash
az acr build --registry $ACR --image retail-search-ranking-engine:latest -f docker/Dockerfile .
az containerapp create \
  --name retail-search-ranking-engine \
  --resource-group $RESOURCE_GROUP \
  --environment $CONTAINER_APP_ENV \
  --image $ACR.azurecr.io/retail-search-ranking-engine:latest \
  --target-port 8000 \
  --ingress external
```

