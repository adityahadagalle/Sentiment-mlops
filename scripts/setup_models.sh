#!/usr/bin/env bash
set -euo pipefail

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

if [ "${1:-}" != "" ]; then
  SRC_DIR="$1"
  if [ ! -d "$SRC_DIR" ]; then
    echo "ERROR: Source directory '$SRC_DIR' does not exist." >&2
    exit 1
  fi
  mkdir -p ./models
  for d in sentiment_roberta_v3_amazon_sst sentiment_distilbert_v2_amazon_sst absa emotion topics; do
    if [ -d "$SRC_DIR/$d" ] && [ ! -d "./models/$d" ]; then
      echo "Copying $d to ./models/$d ..."
      cp -r "$SRC_DIR/$d" "./models/$d"
    fi
  done
fi

PY_BIN=".venv/bin/python"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="python3"
fi

"$PY_BIN" scripts/validate_models.py
echo "Model setup validated. Ready for Docker or local execution."
