# SentimentAI Enterprise — Final MLOps Technical Report

**Institution:** New Horizon College of Engineering — Department of AI & ML  
**Subject:** Machine Learning Operations (MLOps)  
**Target Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`  
**Source Application:** `https://github.com/adityahadagalle/college_mini_project`  
**Report Date:** 2026-12-13

---

## 1. Executive Summary

This project delivers a production-oriented, reproducible **MLOps platform** around the four existing pretrained NLP inference engines of **SentimentAI Enterprise**—strictly adhering to the **no-model-training constraint**. Rather than training or modifying model weights, the platform demonstrates environment reproducibility, 4-engine artifact versioning, structured per-request inference tracking, a 1,020-sample synthetic benchmark logged to MLflow, fault-isolated FastAPI serving, Docker Compose containerization, Prometheus/Grafana observability, an MLOps demonstration dashboard, automated pytest verification, and GitHub Actions CI/CD publishing to GitHub Container Registry (GHCR).

---

## 2. Architecture Overview

```mermaid
flowchart LR
    UI["MLOps Dashboard (Nginx :8080)"] -->|/api, /health, /metrics| API["FastAPI 4-Engine Service (:8000)"]
    API --> S["Sentiment: RoBERTa v3 (+DistilBERT Fallback)"]
    API --> A["ABSA: DeBERTa-v3 (ATE + ALSC)"]
    API --> E["Emotion: RoBERTa-GoEmotions"]
    API --> T["Topic: all-MiniLM-L6-v2 + HDBSCAN"]
    API --> REG["Model Manifest (artifacts/model_manifest.json)"]
    API --> LOG["InferenceTracker (logs/inference_events.jsonl)"]
    API --> PROM["Prometheus (:9090) + Alerts"] --> GRAF["Grafana (:3000)"]
```

---

## 3. Phase-by-Phase Implementation Summary

### Phase 1: Reproducibility & Environment Management
- **Pinned Dependencies:** `requirements.txt` (CPU-compatible PyTorch `2.6.0+cpu`, `transformers==5.23.0`, `fastapi`, `prometheus-client`, `mlflow`, `psutil`) and `requirements-dev.txt` (`pytest`, `httpx`, `ruff`, `pip-audit`).
- **Centralized Config & Validation:** `src/core/config.py` (`pydantic-settings`) validates `LOG_LEVEL`, timeouts, batch limits, and checkpoint directories at startup without hardcoding secrets.
- **Environment Template & Startup Scripts:** `.env.example`, `scripts/start_app.ps1`, `scripts/start_app.sh`.
- **Structured JSON Logging:** `src/core/logging_config.py` outputs structured JSON logs without logging raw sensitive payloads.

### Phase 2: Model & Artifact Versioning (`artifacts/model_manifest.json`)
All four pretrained engines are tracked in `src/registry/model_registry.py` with SHA-256 weight checksums, architecture metadata, load timestamps, device, and status:

| Engine | Model Name | Version | Architecture | Device | Status | SHA-256 Prefix |
|---|---|---|---|---|---|---|
| `sentiment` | `roberta-base-amazon-sst5-v3` | `v3.0.0` | `RobertaForSequenceClassification` | `cuda:0` | `active` | `a015e0b80157b2f7` |
| `absa` | `DeBERTa-v3-ABSA-Modular` | `v1.0.0` | `DebertaV2ForTokenClassification+DebertaV2ForSequenceClassification` | `cuda:0` | `active` | `27d95854735e5fb7` |
| `emotion` | `RoBERTa-GoEmotions-MultiLabel` | `v1.0.0` | `RobertaForSequenceClassification` | `cuda:0` | `active` | `b5d4d7dcce827e2b` |
| `topic` | `all-MiniLM-L6-v2-HDBSCAN` | `v1.0.0` | `BertModel+HDBSCAN` | `cpu` | `active` | `1377e9af0ca0b016` |

### Phase 3: Inference Tracking & 1,020-Sample Synthetic Benchmark
- **Per-Request Tracking (`src/tracking/inference_tracker.py`):** Records `request_id`, `timestamp`, `input_source`, `engine_used`, `model_version`, `prediction`, `confidence`, `latency_ms`, `status`, `error_details`, `cpu_percent`, and `memory_mb`.
- **Synthetic Benchmark (`src/benchmark/run_benchmark.py`):**
  - Dataset: `data/benchmark_synthetic_1000.jsonl` (`1,020` fixed synthetic templates, explicitly marked `SYNTHETIC_BENCHMARK_ONLY`, never used for training).
  - **Actual Measured Results (`reports/benchmark_results.json`, MLflow Run `ee44e446f6324bcab5aa5cde2433fa86`):**
    - Total Elapsed Time: `1.775 s` (`batch_size=32`, `cuda:0`)
    - Throughput: `574.66 samples/sec`
    - Avg Latency / Sample: `1.74 ms`
    - Batch P50 / P95 Latency: `40.657 ms` / `45.37 ms`
    - Mean Confidence: `0.8723` (Uncertain rate: `0.002`)
    - Predicted Distribution: `POSITIVE: 510`, `NEGATIVE: 340`, `NEUTRAL: 170`

### Phase 4: Docker Containerization
- `Dockerfile`: Non-root `appuser` (`UID 10001`), Python `3.11-slim`, `/health` `HEALTHCHECK`, runtime model mounting at `/app/models` (weights are never baked into the image).
- `frontend/Dockerfile` + `frontend/nginx.conf`: Nginx serving the MLOps Control Plane UI on port `8080` and proxying `/api`, `/health`, `/ready`, and `/metrics` to `backend:8000`.
- `docker-compose.yml`: Orchestrates `backend`, `frontend`, `prometheus`, and `grafana` on `mlops-net`.
- **Local Verification Note:** Docker Desktop daemon was not running in this Windows session (`//./pipe/dockerDesktopLinuxEngine` unavailable), so local `docker build` / `docker compose up` could not be executed locally; container build and smoke tests are configured in `.github/workflows/ci.yml`.

### Phase 5: Automated Testing & Linting
- `ruff check src tests`: `All checks passed!`
- `pytest -v`: **8 passed in 19.56s**:
  - `tests/test_api.py` (5 tests: health/readiness, prediction schema & model version, all 4 engines, validation & 503 fault isolation, batch & MLOps endpoints)
  - `tests/test_engines_and_registry.py` (2 tests: startup config validation, real 4-engine loading & SHA-256 manifest verification)
  - `tests/test_monitoring.py` (1 test: `InferenceTracker` aggregation + Prometheus metrics export)
- **Live FastAPI Verification (`uvicorn src.api.main:app --port 8011`):** Verified `/health`, `/api/v1/predict` (`sentiment` and `all` returning sentiment + ABSA + emotion in `376.072 ms`), and `/metrics`.

### Phase 6: GitHub Actions CI/CD
- `.github/workflows/ci.yml`: Runs on `push` and `pull_request` to `main` — Python 3.11 setup, `ruff check`, `pytest` with JUnit XML artifact upload, `pip-audit`, and Docker image build + `/health` & `/metrics` smoke test for both `backend` and `frontend`.
- `.github/workflows/cd.yml`: Triggers after `CI` succeeds on `main` — builds and pushes `ghcr.io/adityahadagalle/sentiment-mlops/backend` and `/frontend` tagged with `sha-<sha>`, `v1.0.0`, and `latest`, verifies the GHCR manifest, and conditionally runs deployment only when `vars.DEPLOY_ENABLED == 'true'` and `secrets.DEPLOY_HOST` are configured.

### Phase 7–9: Monitoring, Reliability & MLOps Dashboard
- **Operational vs. Statistical Monitoring:** Documented in [reports/MONITORING_REPORT.md](MONITORING_REPORT.md). Prometheus (`monitoring/prometheus.yml`, `monitoring/alerts.yml`) and Grafana (`monitoring/grafana/dashboards/sentimentai_mlops.json`) track request counts, P95 latency, error rates, engine availability, and CPU/memory usage.
- **Reliability (`src/inference/engines.py`):** Engine-level fault isolation, request timeouts (`INFERENCE_TIMEOUT_SEC=15.0`), controlled safe retries on transient timeouts only, no fabricated predictions on failure, and clean `ThreadPoolExecutor` shutdown.
- **MLOps Demonstration UI (`frontend/index.html`):** Displays all 4 registered engines, versions, SHA-256 checksums, live KPIs, interactive inference tester, and recent inference request logs.
