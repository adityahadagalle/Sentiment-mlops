# SentimentAI MLOps Deployment Guide

## 1. Local Python Deployment

```bash
# Activate virtual environment
.venv\Scripts\activate

# Run FastAPI inference service
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## 2. Docker & Docker Compose Deployment

### Build and Run with Docker Compose
```bash
docker compose up --build -d
docker compose ps
```

### Build and Run Directly with Docker
```bash
docker build -t sentiment-mlops-api:latest .
docker run -d --name sentiment-mlops-api \
  -p 8000:8000 \
  -v ${PWD}/artifacts:/app/artifacts:ro \
  -e ARTIFACTS_DIR=/app/artifacts \
  sentiment-mlops-api:latest
```

### Verify All API Endpoints
```bash
# Health check
curl http://127.0.0.1:8000/health

# Model metadata
curl http://127.0.0.1:8000/model/info

# Single prediction
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Excellent product, works smoothly and arrived fast!\"}"

# Batch prediction
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d "{\"texts\": [\"Great quality!\", \"Terrible, broke immediately.\"]}"

# Prometheus metrics
curl http://127.0.0.1:8000/metrics
```

## 3. GitHub Container Registry (GHCR)

After CI passes on `main`, `.github/workflows/cd.yml` builds and pushes:
- `ghcr.io/adityahadagalle/sentiment-mlops:sha-<commit_sha>`
- `ghcr.io/adityahadagalle/sentiment-mlops:v1.0.0`
- `ghcr.io/adityahadagalle/sentiment-mlops:latest`

Pull and run from GHCR:
```bash
docker pull ghcr.io/adityahadagalle/sentiment-mlops:latest
docker run -d -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts:ro ghcr.io/adityahadagalle/sentiment-mlops:latest
```

## 4. Model Rollback Procedure

To roll back production to a previous immutable version (e.g., `v1.0.0-baseline`):
```bash
python -c "from pathlib import Path; from src.registry.model_registry import ModelRegistry; ModelRegistry(Path('artifacts')).rollback_production('v1.0.0-baseline')"
docker compose restart sentiment-api
```
