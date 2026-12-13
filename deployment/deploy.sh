#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-latest}"
REGISTRY="${REGISTRY:-ghcr.io/adityahadagalle/sentiment-mlops}"

echo "Pulling images with tag: ${TAG}"
docker pull "${REGISTRY}/backend:${TAG}"
docker pull "${REGISTRY}/frontend:${TAG}"

echo "Starting stack via docker compose..."
docker compose up -d --remove-orphans

echo "Verifying /health endpoint..."
sleep 5
curl -fsS http://127.0.0.1:8000/health
echo ""
echo "Deployment verified."
