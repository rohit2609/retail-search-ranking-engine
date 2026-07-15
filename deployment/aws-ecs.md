# AWS ECS

```bash
aws ecr create-repository --repository-name retail-search-ranking-engine
docker build -f docker/Dockerfile -t retail-search-ranking-engine .
docker tag retail-search-ranking-engine:latest $ACCOUNT.dkr.ecr.$REGION.amazonaws.com/retail-search-ranking-engine:latest
docker push $ACCOUNT.dkr.ecr.$REGION.amazonaws.com/retail-search-ranking-engine:latest
```

Create an ECS Fargate service exposing container port `8000` and configure `/health` as the load balancer health check path.

