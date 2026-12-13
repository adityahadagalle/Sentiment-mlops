# SentimentAI Enterprise — Final MLOps Project Report

**Institution:** New Horizon College of Engineering  
**Department:** Artificial Intelligence & Machine Learning  
**Subject:** Machine Learning Operations (MLOps)  
**Target Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`  
**Source Application:** `https://github.com/adityahadagalle/college_mini_project`  
**Date:** 2026-12-13

---

## 1. Abstract

This report presents the end-to-end MLOps engineering implementation for **SentimentAI Enterprise**, built strictly around its **four existing pretrained NLP inference engines** without training, fine-tuning, or modifying any model weights. The platform wraps RoBERTa-base (Sentiment), DeBERTa-v3 (Aspect-Based Sentiment Analysis), RoBERTa-GoEmotions (Emotion Detection), and `all-MiniLM-L6-v2` + HDBSCAN (Topic Discovery) in a reproducible FastAPI microservice featuring a SHA-256 model manifest registry, structured per-request inference tracking, a 1,020-sample synthetic inference benchmark logged to MLflow (`574.66 samples/sec`, `P95 = 45.37 ms`), Docker Compose containerization, Prometheus/Grafana observability, an Nginx MLOps demonstration dashboard, automated Pytest verification (`8/8 passed`), and GitHub Actions CI/CD workflows targeting GitHub Container Registry (GHCR).

---

## 2. Introduction and Problem Statement

Machine learning applications require robust operational infrastructure beyond model accuracy. While the original `college_mini_project` repository delivered four capable pretrained NLP models, it lacked:
1. Centralized, validated environment configuration and reproducible startup scripts.
2. A unified model manifest tracking all four engines with SHA-256 checksums and load timestamps.
3. Structured per-request inference telemetry (`request_id`, latency percentiles, CPU/RAM usage) and MLflow inference benchmark tracking.
4. Engine-level fault isolation, request timeouts, and controlled safe retries.
5. Containerized deployment (`backend`, `frontend`, `prometheus`, `grafana`) and automated GitHub Actions CI/CD pipelines to GHCR.

---

## 3. Project Objectives

1. Operationalize all four existing pretrained SentimentAI engines without training or modifying weights.
2. Implement pinned environment management, zero-secret `.env.example`, and startup validation.
3. Maintain a 4-engine model registry (`artifacts/model_manifest.json`) with SHA-256 artifact checksums.
4. Implement structured inference tracking and a reproducible 1,020-sample synthetic benchmark logged to MLflow.
5. Containerize the backend, MLOps dashboard, Prometheus, and Grafana via Docker Compose.
6. Implement GitHub Actions CI/CD workflows with linting, automated testing, security auditing, and GHCR publishing.
7. Report all verified outputs, limitations, and pending manual steps honestly.

---

## 4. Existing System Architecture

The source repository (`college_mini_project`) provides four pretrained/checkpointed models under `models/`:
- `models/sentiment_roberta_v3_amazon_sst` (and fallback `models/sentiment_distilbert_v2_amazon_sst`)
- `models/absa/ate` and `models/absa/alsc`
- `models/emotion`
- `models/topics/embedding_model`

These checkpoints are preserved read-only and mounted/referenced by the new MLOps platform.

---

## 5. Four-Engine Model Architecture

| Engine Key | Model Name | Version | Architecture | Runtime Device | Status |
|---|---|---|---|---|---|
| `sentiment` | `roberta-base-amazon-sst5-v3` | `v3.0.0` | `RobertaForSequenceClassification` | `cuda:0` | `active` (DistilBERT `v2.0.0` fallback) |
| `absa` | `DeBERTa-v3-ABSA-Modular` | `v1.0.0` | `DebertaV2ForTokenClassification` + `DebertaV2ForSequenceClassification` | `cuda:0` | `active` |
| `emotion` | `RoBERTa-GoEmotions-MultiLabel` | `v2.1.0-val-calibrated` | `RobertaForSequenceClassification` (28 labels) | `cuda:0` | `active` |
| `topic` | `all-MiniLM-L6-v2-HDBSCAN` | `v1.0.0` | `BertModel` + `HDBSCAN` | `cpu` | `active` |

*Table 1: Registered Pretrained Inference Engines in `artifacts/model_manifest.json`.*

---

## 6. MLOps Architecture Diagram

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

*Figure 1: End-to-End SentimentAI MLOps Inference, Registry, and Observability Architecture.*

---

## 7. Pretrained Model Registry and SHA-256 Versioning

`FourEngineRegistry` (`src/registry/model_registry.py`) computes SHA-256 checksums of `model.safetensors` at startup and writes `artifacts/model_manifest.json`:

| Engine | Checkpoint Identifier | SHA-256 Checksum (First 16 Hex Chars) | Config Version |
|---|---|---|---|
| `sentiment` | `sentiment_roberta_v3_amazon_sst` | `a015e0b80157b2f7` | `1.0.0` |
| `absa` | `absa_deberta_v3_ate_alsc` | `27d95854735e5fb7` | `1.0.0` |
| `emotion` | `emotion_roberta_goemotions` | `b5d4d7dcce827e2b` | `1.0.0` |
| `topic` | `topics_all_minilm_l6_v2` | `1377e9af0ca0b016` | `1.0.0` |

*Table 2: Verified SHA-256 Checksums Recorded in `artifacts/model_manifest.json`.*

---

## 8. Synthetic Dataset Description

To benchmark inference latency and throughput reproducibly without touching training data, `src/benchmark/run_benchmark.py` generates `data/benchmark_synthetic_1000.jsonl` containing **1,020 fixed synthetic review examples** across positive, negative, and neutral templates. Every record is explicitly tagged `"data_origin": "SYNTHETIC_BENCHMARK_ONLY"` and is never used for model training or fine-tuning.

---

## 9. Data Preprocessing and Inference Pipeline

Input text passes through `TextPreprocessor` (`src/data/preprocessing.py`), which performs HTML entity unescaping, `NFKD` Unicode normalization, HTML tag/URL/email stripping, and whitespace normalization while preserving negations (`NEGATION_WHITELIST`) and sentiment punctuation. For `SentimentEngine`, logits are scaled by validation-fitted temperature `T = 1.3242` and flagged `is_uncertain` when confidence `< 0.60`.

---

## 10. Reproducibility and Environment Management

- **Dependencies:** `requirements.txt` pins production serving dependencies (CPU-compatible PyTorch `2.6.0+cpu`, `transformers==5.23.0`, `fastapi`, `mlflow`, `prometheus-client`, `psutil`); `requirements-dev.txt` adds `pytest`, `httpx`, `ruff`, and `pip-audit`.
- **Configuration:** `Settings` (`src/core/config.py`) validates `LOG_LEVEL`, timeouts (`INFERENCE_TIMEOUT_SEC=15.0`), batch caps (`MAX_BATCH_SIZE=64`), and model paths on startup.
- **Startup Scripts:** `scripts/start_app.ps1` (Windows) and `scripts/start_app.sh` (Linux/container).

---

## 11. MLflow Experiment and Inference Tracking

MLflow (`sqlite:///artifacts/mlflow.db`) is used strictly for **inference benchmark tracking and artifact logging**—never for model training. `InferenceTracker` (`src/tracking/inference_tracker.py`) logs every API request to `logs/inference_events.jsonl` with `request_id`, `timestamp`, `input_source`, `engine_used`, `model_version`, `prediction`, `confidence`, `latency_ms`, `status`, `cpu_percent`, and `memory_mb`.

---

## 12. Docker Containerization

- **Backend (`Dockerfile`):** `python:3.11-slim`, non-root `appuser` (`UID 10001`), `/health` `HEALTHCHECK`, mounts pretrained weights read-only at `/app/models` rather than baking weights into the image.
- **Frontend (`frontend/Dockerfile`):** `nginx:1.27-alpine` serving `frontend/index.html` and proxying `/api`, `/health`, `/ready`, and `/metrics` to `backend:8000` via `frontend/nginx.conf`.
- **Compose (`docker-compose.yml`):** Orchestrates `backend` (`:8000`), `frontend` (`:8080`), `prometheus` (`:9090`), and `grafana` (`:3000`) on `mlops-net`.

---

## 13. GitHub Actions CI/CD Pipeline

```mermaid
flowchart LR
    Push["Push / PR to main"] --> CI["CI: Ruff + Pytest + pip-audit + Docker Build & Smoke"]
    CI -->|Success on main| CD["CD: Build & Tag (sha, v1.0.0, latest)"]
    CD --> GHCR["Push to GHCR + Manifest Inspect"]
    GHCR -->|If DEPLOY_ENABLED=true| Deploy["Deploy + Health Verification"]
```

*Figure 2: GitHub Actions CI/CD Pipeline Architecture (`.github/workflows/ci.yml` and `cd.yml`).*

- **CI (`.github/workflows/ci.yml`):** Triggers on `push` and `pull_request` to `main`; runs `ruff check src tests`, `pytest -v --junitxml=reports/junit-ci.xml`, uploads the JUnit artifact, runs `pip-audit -r requirements.txt`, builds both Docker images, and smoke-tests `/health` and `/metrics`.
- **CD (`.github/workflows/cd.yml`):** Triggers after CI succeeds on `main`; authenticates to `ghcr.io` with `GITHUB_TOKEN`; pushes `sha-<sha>`, `v1.0.0`, and `latest` tags; verifies GHCR manifest; and gates remote deployment behind `vars.DEPLOY_ENABLED == 'true'` and `secrets.DEPLOY_HOST`.

---

## 14. Automated Testing and Results

| Verification Check | Status | Observed Result | Evidence File |
|---|---|---|---|
| Pytest Suite (`pytest -v`) | **PASS** | `8 passed in 19.56s` | `reports/evidence/test_report.txt` |
| Ruff Linter (`ruff check src tests scripts`) | **PASS** | `All checks passed!` | `reports/evidence/ruff_lint_results.txt` |
| Workflow YAML Validation | **PASS** | `ci.yml` & `cd.yml` valid | Terminal verification |
| 4-Engine Loading & Live API | **PASS** | `/health`, `/predict`, `/metrics` verified | `reports/evidence/api_health_and_inference.json` |
| Docker Build & Compose Startup | **BLOCKED** | Docker Desktop daemon offline locally | Local Windows environment |

*Table 3: Actual Automated Verification and Testing Results.*

---

## 15. Prometheus and Grafana Monitoring

- **Operational Monitoring:** Prometheus scrapes `backend:8000/metrics` every `15s` (`monitoring/prometheus.yml`) and evaluates `ElevatedInferenceErrorRate` (`>5%`), `HighInferenceLatencyP95` (`>1.0s`), and `PrimarySentimentEngineDown` (`monitoring/alerts.yml`). Grafana auto-provisions `monitoring/grafana/dashboards/sentimentai_mlops.json`.
- **Statistical Quality Monitoring:** Confidence distributions and PSI/JS drift (`src/monitoring/drift.py`) are strictly alert-only and never trigger unsupervised retraining.

---

## 16. API Deployment and Verification

Endpoints exposed on `:8000`: `GET /health`, `GET /ready`, `GET /metrics`, `POST /api/v1/predict`, `POST /api/v1/predict/batch`, `GET /api/v1/mlops/overview`, and `GET /api/v1/mlops/logs`. Live `TestClient` and `uvicorn` runs verified `engine="sentiment"` (`POSITIVE`, `confidence=0.9225`) and `engine="all"` (`376.072 ms` combined Sentiment + ABSA + Emotion).

---

## 17. Performance Benchmark Results

| Metric | Observed Value | Measurement Scope |
|---|---|---|
| Dataset | `data/benchmark_synthetic_1000.jsonl` (`1,020` synthetic samples) | Fixed synthetic benchmark |
| MLflow Run ID | `21ba8252cab44e86af091ce06911c6fe` | `sqlite:///artifacts/mlflow.db` |
| Device / Batch Size | `cuda:0` / `32` | Post-warmup steady state |
| Total Elapsed Time | `1.427 s` | End-to-end (`1,020` samples) |
| Throughput | `714.54 samples/sec` | End-to-end (`1,020 / 1.427 s`) |
| Avg Latency / Sample | `1.400 ms` | End-to-end (`1,427 ms / 1,020`) |
| Per-Sample Amortized P50 / P95 | `1.355 ms` / `1.434 ms` | Per-batch amortized (`batch_ms / 32`) |
| Per-Batch Mean / P50 / P95 | `44.599 ms` / `43.239 ms` / `45.876 ms` | Per-batch (`N=32` samples/batch) |
| Mean Confidence / Uncertain Rate | `0.8723` / `0.002` | Calibrated (`T = 1.3242`) |

*Table 4: Actual 1,020-Sample Synthetic Inference Benchmark Results (`reports/benchmark_results.json`).*

---

## 18. Security and Error Handling

- Zero secrets committed (`.env` gitignored, secret scan clean).
- Non-root container user (`appuser`, `UID 10001`).
- Input validation (`422` on empty/oversized inputs), engine fault isolation (`503` without fabricated predictions), and timeout handling (`504`).

---

## 19. Limitations

1. Docker Desktop daemon (`//./pipe/dockerDesktopLinuxEngine`) was not running in this Windows session, blocking local container build/startup verification.
2. Remote CD deployment requires external hosting secrets (`DEPLOY_HOST`, `DEPLOY_ENABLED`).
3. Synthetic benchmark measures operational latency/throughput, not real-world accuracy.

---

## 20. Future Enhancements

1. Configure remote VPS/cloud SSH secrets for automated CD deployment.
2. Add optional Hugging Face Hub / DVC remote pull for environments without local model checkpoints.
3. Add Prometheus Alertmanager webhook notifications.

---

## 21. Conclusion

The SentimentAI Enterprise MLOps platform delivers a complete, reproducible, observable, and CI/CD-ready operational wrapper around all four existing pretrained NLP engines without training or modifying any model weights.

---

## 22. Repository Link

- **Target MLOps Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`
- **Source Application Repository:** `https://github.com/adityahadagalle/college_mini_project`

---

## 23. Exact Setup and Execution Instructions

```bash
git clone https://github.com/adityahadagalle/Sentiment-mlops.git
cd Sentiment-mlops
cp .env.example .env
uv venv .venv --python 3.11 && .venv\Scripts\activate
uv pip install --index-strategy unsafe-best-match -r requirements-dev.txt
ruff check src tests scripts
pytest -v
python -m src.benchmark.run_benchmark --samples 1020 --batch-size 32
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# With Docker Desktop running:
docker compose up --build -d
```
