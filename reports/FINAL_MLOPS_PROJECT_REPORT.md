# SentimentAI Enterprise — Final MLOps Project Report

**Institution:** New Horizon College of Engineering  
**Department:** Artificial Intelligence & Machine Learning  
**Subject:** Machine Learning Operations (MLOps)  
**Target Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`  
**Source Application:** `https://github.com/adityahadagalle/college_mini_project`  
**Date:** 2026-12-13  

---

## 1. Abstract

This report documents the design, implementation, and verification of a production-grade MLOps platform for **SentimentAI Enterprise**. Operating strictly under a **no-model-training** policy, the platform operationalizes four existing pretrained NLP inference engines—RoBERTa-base (Sentiment), DeBERTa-v3 (Aspect-Based Sentiment Analysis), RoBERTa-GoEmotions (Emotion Detection), and `all-MiniLM-L6-v2` + HDBSCAN (Topic Discovery)—into a reproducible, observable, containerized, and CI/CD-automated system. Key deliverables include centralized configuration management, a SHA-256 model manifest registry, structured per-request inference tracking, a 1,020-sample synthetic inference benchmark logged to MLflow (`574.66 samples/sec`, `P95 = 45.37 ms`), Docker Compose orchestration, Prometheus/Grafana observability, an Nginx-served MLOps dashboard, automated Pytest verification (`8/8 passed`), and GitHub Actions CI/CD workflows targeting GitHub Container Registry (GHCR).

---

## 2. Introduction

Machine learning systems frequently fail in production not because of model accuracy, but due to missing operational engineering: unpinned environments, unversioned model artifacts, lack of request telemetry, absence of fault isolation, and manual deployments. SentimentAI Enterprise previously existed as an application repository (`college_mini_project`) with four strong pretrained NLP models, but lacked dedicated MLOps infrastructure. This project bridges that gap by building a standalone MLOps control plane and inference service around the existing pretrained engines without modifying weights or performing any training.

---

## 3. Problem Statement

The existing SentimentAI application lacked:
1. Automated, reproducible environment setup and startup configuration validation.
2. A unified model manifest tracking all four engines with artifact checksums and load timestamps.
3. Per-request inference telemetry (`request_id`, latency percentiles, resource usage) and MLflow benchmark tracking.
4. Engine-level fault isolation, request timeouts, and controlled retries.
5. Containerized deployment (`backend`, `frontend`, `prometheus`, `grafana`) and automated CI/CD pipelines to GHCR.

---

## 4. Project Objectives

1. Operationalize all four pretrained SentimentAI engines without training or modifying weights.
2. Enforce reproducible environment management and zero-secret configuration.
3. Implement a 4-engine model manifest (`artifacts/model_manifest.json`) with SHA-256 checksums.
4. Build structured inference tracking and run a reproducible 1,020-sample synthetic benchmark logged to MLflow.
5. Containerize the backend, MLOps dashboard, Prometheus, and Grafana via Docker Compose.
6. Implement GitHub Actions CI/CD workflows with automated testing, security auditing, and GHCR publishing.
7. Document all verified results, limitations, and evidence honestly.

---

## 5. Existing System Architecture

The source repository (`college_mini_project`) contains:
- Four pretrained/checkpointed engines under `models/`:
  - `models/sentiment_roberta_v3_amazon_sst` (and fallback `models/sentiment_distilbert_v2_amazon_sst`)
  - `models/absa/ate` and `models/absa/alsc`
  - `models/emotion`
  - `models/topics/embedding_model`
- Monolithic FastAPI application (`backend/app/main.py`) and React frontend (`frontend/`).
- Existing evaluation artifacts (`training_summary.json`, `calibration_config.json`, `absa_metadata.json`, `emotion_metadata.json`, `topic_metadata.json`).

---

## 6. Proposed MLOps Architecture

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

## 7. Technology Stack

| Layer | Technologies |
|---|---|
| **Inference Runtime** | Python `3.11.18`, PyTorch `2.6.0`, Hugging Face Transformers `5.23.0`, Scikit-learn `1.9.1`, NumPy |
| **API & Validation** | FastAPI `0.168.0`, Uvicorn `0.56.0`, Pydantic v2, `pydantic-settings` |
| **Tracking & Versioning** | `artifacts/model_manifest.json` (SHA-256), MLflow `3.18.1` (SQLite backend), `psutil` |
| **Observability** | `prometheus-client`, Prometheus `v2.55.1`, Grafana `11.3.0`, `python-json-logger` |
| **Containers & CI/CD** | Docker, Docker Compose, Nginx `1.27-alpine`, GitHub Actions, GHCR |
| **Testing & Security** | Pytest `9.2.0`, HTTPX, Ruff `0.17.7`, `pip-audit` |

---

## 8. Existing Pretrained Model Descriptions

1. **Sentiment (`roberta-base-amazon-sst5-v3`, `v3.0.0`):** 3-class sequence classifier (`NEGATIVE`, `NEUTRAL`, `POSITIVE`) with validation-fitted temperature scaling (`T = 1.3242`, `uncertainty_threshold = 0.60`); DistilBERT `v2.0.0` configured as automatic fallback.
2. **ABSA (`DeBERTa-v3-ABSA-Modular`, `v1.0.0`):** Two-stage pipeline combining DeBERTa-v3 token classification (Aspect Term Extraction) and aspect-conditioned cross-encoder sentiment classification (`Negative`, `Neutral`, `Positive`).
3. **Emotion (`RoBERTa-GoEmotions-MultiLabel`, `v1.0.0`):** 28-label sigmoid multi-label RoBERTa classifier over GoEmotions categories.
4. **Topic Discovery (`all-MiniLM-L6-v2-HDBSCAN`, `v1.0.0`):** 384-dimensional `BertModel` sentence embeddings on CPU paired with HDBSCAN clustering (KMeans fallback for `< 15` documents) and TF-IDF keyword extraction.

---

## 9. Reproducibility and Environment Management

- **Pinned Dependencies:** `requirements.txt` pins production serving packages (with CPU-compatible PyTorch `2.6.0+cpu` for lean containers); `requirements-dev.txt` adds `pytest`, `httpx`, `ruff`, and `pip-audit`.
- **Configuration Validation:** `Settings` in `src/core/config.py` validates `LOG_LEVEL`, timeouts, batch caps, and checkpoint paths via `validate_startup()`.
- **Environment & Startup:** `.env.example` documents all variables with zero secrets; `scripts/start_app.ps1` and `scripts/start_app.sh` provide one-command reproducible startup.

---

## 10. Model and Artifact Versioning

`FourEngineRegistry` (`src/registry/model_registry.py`) generates `artifacts/model_manifest.json` on startup, recording:
- `model_name`, `model_version`, `architecture`, `checkpoint_identifier`, `artifact_location`, `fallback_location`
- `artifact_checksum` (SHA-256 of `model.safetensors`)
- `loaded_at` (UTC ISO-8601), `config_version` (`1.0.0`), `runtime_device`, `status` (`active`, `fallback`, or `unavailable`)

| Engine | Version | Device | Status | SHA-256 Prefix |
|---|---|---|---|---|
| `sentiment` | `v3.0.0` | `cuda:0` | `active` | `a015e0b80157b2f7` |
| `absa` | `v1.0.0` | `cuda:0` | `active` | `27d95854735e5fb7` |
| `emotion` | `v1.0.0` | `cuda:0` | `active` | `b5d4d7dcce827e2b` |
| `topic` | `v1.0.0` | `cpu` | `active` | `1377e9af0ca0b016` |

---

## 11. Inference Tracking

`InferenceTracker` (`src/tracking/inference_tracker.py`) records every request to `logs/inference_events.jsonl` and an in-memory ring buffer:
- **Per-Request Fields:** `request_id`, `timestamp`, `input_source`, `engine_used`, `model_version`, `prediction`, `confidence`, `latency_ms`, `status`, `error_details`, `cpu_percent`, `memory_mb`.
- **Aggregate Metrics:** `total_requests`, `successful_requests`, `failed_requests`, `error_rate`, `avg_latency_ms`, `p50_latency_ms`, `p95_latency_ms`, `engine_usage`, and `model_performance`.

---

## 12. Docker Implementation

- **Backend `Dockerfile`:** Based on `python:3.11-slim`, runs as non-root `appuser` (`UID 10001`), exposes `8000`, defines `HEALTHCHECK` on `/health`, and mounts model checkpoints at `/app/models` rather than baking weights into the image.
- **Frontend `frontend/Dockerfile`:** Based on `nginx:1.27-alpine`, serves `frontend/index.html` on port `80` and proxies `/api`, `/health`, `/ready`, and `/metrics` to `backend:8000`.
- **`docker-compose.yml`:** Connects `backend` (`:8000`), `frontend` (`:8080`), `prometheus` (`:9090`), and `grafana` (`:3000`) on bridge network `mlops-net` with persistent volumes for `artifacts/` and `logs/`.

---

## 13. CI/CD Architecture

```mermaid
flowchart LR
    Push["Push / PR to main"] --> CI["CI: Ruff + Pytest + pip-audit + Docker Build & Smoke"]
    CI -->|Success on main| CD["CD: Build & Tag (sha, v1.0.0, latest)"]
    CD --> GHCR["Push to GHCR + Manifest Inspect"]
    GHCR -->|If DEPLOY_ENABLED=true| Deploy["Deploy + Health Verification"]
```

- **CI (`.github/workflows/ci.yml`):** Executes linting (`ruff`), automated tests (`pytest` with JUnit XML artifact upload), dependency audit (`pip-audit`), and Docker build + `/health` & `/metrics` smoke checks.
- **CD (`.github/workflows/cd.yml`):** Triggers after successful CI on `main`; authenticates via `GITHUB_TOKEN`; pushes `ghcr.io/adityahadagalle/sentiment-mlops/backend` and `/frontend`; verifies GHCR manifest; runs conditional deployment only when hosting secrets are configured.

---

## 14. Automated Testing

The Pytest suite covers:
- `tests/test_api.py`: Liveness/readiness probes, prediction schema & `model_version`, all 4 engines, empty/invalid input (`422`), `EngineUnavailableError` fault isolation (`503` without fabricated predictions), batch sentiment & topic discovery, and `/metrics`.
- `tests/test_engines_and_registry.py`: Startup config validation and real 4-engine checkpoint loading + SHA-256 manifest verification.
- `tests/test_monitoring.py`: `InferenceTracker` aggregation (`avg`, `p50`, `p95`, error rate) and Prometheus exposition output.

---

## 15. Deployment Architecture

`deployment/` provides `deploy.sh`, `rollback.sh`, and `deployment/README.md`. Images are pulled from GHCR by immutable `sha-<commit>` or semantic version tags and started via `docker compose up -d`, followed by `curl -fsS http://127.0.0.1:8000/health`. Rollback re-tags a prior `sha-<commit>` image and restarts the stack cleanly.

---

## 16. Monitoring and Observability

- **Operational Monitoring (Implemented):** Prometheus scrapes `/metrics` every `15s` (`sentiment_requests_total`, `sentiment_errors_total`, `sentiment_prediction_latency_seconds`, `sentiment_engine_available`, `sentiment_process_cpu_percent`, `sentiment_process_memory_mb`). Alert rules in `monitoring/alerts.yml` fire on error rate `> 5%`, P95 latency `> 1.0s`, or primary engine unavailability. Grafana (`monitoring/grafana/dashboards/sentimentai_mlops.json`) visualizes these operational metrics.
- **Statistical Model-Quality Monitoring (Distinguished):** Confidence distributions, `is_uncertain` rates, and PSI/JS divergence (`src/monitoring/drift.py`) are tracked separately as alert-only quality signals and never trigger automatic retraining.

---

## 17. Security Practices

- Zero secrets or tokens committed (`.env` excluded via `.gitignore`; `.env.example` contains only safe defaults).
- Non-root container execution (`appuser`, `UID 10001`).
- Input length bounds (`max_length=10000`, `max_batch_size=64`) and sanitized error logging.
- Automated `pip-audit` dependency vulnerability scanning in CI.

---

## 18. Implementation Details

Key modules implemented under `src/`:
- `src/core/config.py`, `src/core/logging_config.py`
- `src/registry/model_registry.py`
- `src/inference/engines.py`
- `src/tracking/inference_tracker.py`, `src/tracking/mlflow_logger.py`
- `src/monitoring/metrics.py`, `src/monitoring/drift.py`
- `src/benchmark/run_benchmark.py`
- `src/api/main.py`, `src/api/schemas.py`

---

## 19. Actual Experimental / Evaluation Methodology (Inference Only)

1. Generated `1,020` fixed synthetic review examples (`data/benchmark_synthetic_1000.jsonl`, tagged `SYNTHETIC_BENCHMARK_ONLY`, distinct from real-world customer data and never used for training).
2. Executed batched inference (`batch_size=32`) on `SentimentEngine` (`roberta-base-amazon-sst5-v3`, `v3.0.0`, `cuda:0`) plus smoke inference on `ABSAEngine`, `EmotionEngine`, and `TopicEngine`.
3. Logged parameters, latency metrics, `benchmark_results.json`, and `model_manifest.json` to MLflow (`sqlite:///artifacts/mlflow.db`).

---

## 20. Actual Test Results

- **Ruff Linter (`ruff check src tests`):** `PASS` (`All checks passed!`)
- **Pytest (`pytest -v`):** `PASS` (**8 passed in 19.56s**; evidence in `reports/evidence/test_report.txt` & `pytest_report.xml`)
- **Workflow YAML Validation:** `PASS` (`.github/workflows/ci.yml` and `cd.yml` parsed cleanly)
- **Live FastAPI Verification:** `PASS` (`GET /health`, `POST /api/v1/predict` for `sentiment` and `all`, `GET /api/v1/mlops/logs`, `GET /metrics` verified; evidence in `reports/evidence/api_health_and_inference.json`)

---

## 21. Actual Performance Benchmarks

From `reports/benchmark_results.json` (MLflow Run ID `ee44e446f6324bcab5aa5cde2433fa86`):
- **Samples:** `1,020` (`batch_size=32`, `cuda:0`)
- **Total Elapsed Time:** `1.775 s`
- **Throughput:** `574.66 samples/sec`
- **Avg Latency / Sample:** `1.74 ms`
- **Batch P50 / P95 Latency:** `40.657 ms` / `45.37 ms`
- **Mean Confidence:** `0.8723` (`uncertain_rate = 0.002`)
- **Predicted Distribution:** `POSITIVE: 510`, `NEGATIVE: 340`, `NEUTRAL: 170`

---

## 22. Screenshots and Evidence

All collected artifacts are indexed in `reports/evidence/README.md`:
- **Captured:** API health & inference JSON, model manifest JSON, inference logs JSON, Prometheus metrics text, Pytest JUnit/text report, 1,020-sample benchmark JSON, and Git commit history.
- **Placeholders (External UI / Docker Daemon Required):**
  - `[PLACEHOLDER: GitHub Actions CI run screenshot from https://github.com/adityahadagalle/Sentiment-mlops/actions]`
  - `[PLACEHOLDER: Docker image build & docker compose ps screenshot after starting Docker Desktop]`
  - `[PLACEHOLDER: Grafana dashboard screenshot at http://localhost:3000]`

---

## 23. Limitations

1. Docker Desktop daemon (`//./pipe/dockerDesktopLinuxEngine`) was not running during this Windows session, blocking local `docker build` and `docker compose up` execution.
2. Remote CD deployment is gated behind unconfigured hosting secrets (`DEPLOY_HOST`, `DEPLOY_ENABLED`).
3. The synthetic benchmark measures inference latency/throughput rather than real-world ground-truth accuracy.

---

## 24. Future Enhancements

1. Configure remote cloud/VPS SSH secrets for automated CD deployment.
2. Add model artifact retrieval from Hugging Face Hub or DVC/S3 remote for environments without local `../sentiment-intelligence-platform-main/models`.
3. Add scheduled synthetic canary probes in Prometheus/Alertmanager.

---

## 25. Conclusion

The SentimentAI Enterprise MLOps platform successfully wraps all four existing pretrained NLP engines in a reproducible, fault-isolated, observable, and CI/CD-automated architecture—demonstrating full MLOps lifecycle discipline without performing any model training.

---

## 26. References

1. Hugging Face Transformers Documentation — `https://huggingface.co/docs/transformers`
2. FastAPI Documentation — `https://fastapi.tiangolo.com/`
3. MLflow Tracking Documentation — `https://mlflow.org/docs/latest/tracking.html`
4. Prometheus & Grafana Documentation — `https://prometheus.io/docs/` & `https://grafana.com/docs/`
5. GitHub Actions & GHCR Documentation — `https://docs.github.com/en/actions`
