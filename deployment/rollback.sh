#!/usr/bin/env bash
set -euo pipefail

PREV_TAG="${1:?Usage: rollback.sh <previous-image-tag>}"
REGISTRY="${REGISTRY:-ghcr.io/adityahadagalle/sentiment-mlops}"

echo "Rolling back to ${PREV_TAG}..."
docker pull "${REGISTRY}/backend:${PREV_TAG}"
docker pull "${REGISTRY}/frontend:${PREV_TAG}"
docker tag "${REGISTRY}/backend:${PREV_TAG}" sentiment-mlops-backend:latest
docker tag "${REGISTRY}/frontend:${PREV_TAG}" sentiment-mlops-frontend:latest

docker compose up -d --no-build
sleep 5
curl -fsS http://127.0.0.1:8000/health
echo ""
echo "Rollback to ${PREV_TAG} completed."
