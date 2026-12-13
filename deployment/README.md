# Deployment Architecture & Scripts

This directory contains deployment and rollback helpers for the containerized SentimentAI MLOps stack.

## Target Architecture
- **Container Registry:** `ghcr.io/adityahadagalle/sentiment-mlops/backend` and `/frontend`
- **Services:** `backend` (`:8000`), `frontend` (`:8080`), `prometheus` (`:9090`), `grafana` (`:3000`)
- **Model Storage Strategy:** Pretrained model checkpoints are mounted read-only into `/app/models` rather than baked into the Docker image.

## Required GitHub Actions Secrets / Variables for Automated CD Deployment
- `vars.DEPLOY_ENABLED = "true"`
- `secrets.DEPLOY_HOST` (target server hostname or IP)
- `secrets.DEPLOY_USER` (SSH user)
- `vars.DEPLOY_HEALTH_URL` (e.g., `https://sentiment.example.com/health`)

## Manual Deployment & Rollback
```bash
# Deploy specific version tag (default: latest)
bash deployment/deploy.sh v1.0.0

# Roll back to a previous immutable SHA tag
bash deployment/rollback.sh sha-<previous_commit_sha>
```
