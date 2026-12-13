#!/usr/bin/env bash
set -euo pipefail

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo "Starting SentimentAI MLOps API..."
exec uvicorn src.api.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
