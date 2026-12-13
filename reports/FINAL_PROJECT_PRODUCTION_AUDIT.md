# Final Project Production Audit — SentimentAI MLOps

**Repository:** `https://github.com/adityahadagalle/Sentiment-mlops` (`C:\Users\adity\Downloads\Sentiment-mlops`)  
**Audit Date:** 2026-12-13  
**Policy:** Zero model training, zero checkpoint modifications, honest `PASS` / `FAIL` / `BLOCKED` / `NOT TESTED` reporting.

---

## 1. Executive Summary

A complete end-to-end production audit of **SentimentAI Enterprise — MLOps** was executed across Git hygiene, ABSA checkpoint versioning, Docker Compose runtime, all four pretrained NLP engines, FastAPI reliability/security, Prometheus & Grafana observability, GitHub Actions CI/CD, and performance benchmarking. All core local and containerized checks **PASSED** after resolving an ABSA metadata version mismatch (`v1.0.0` stale metadata vs. actual `v2.0.0` `alsc/` weights) and Grafana's host port `3000` conflict (`3001:3000`).

---

## 2. Repository and GitHub Verification

- **Status:** **PASS**
- **Branch & Remote:** `main` pushed to `https://github.com/adityahadagalle/Sentiment-mlops.git` (`8b7c4844e4c352363c515795e3d918ed8918477b` verified via `git ls-remote origin refs/heads/main`).
- **Safety Audit:** Zero tracked files `> 500 KB`, zero secrets/credentials, `.env` and `models/` excluded via `.gitignore`.

---

## 3. Four-Engine Checkpoint Verification

- **Status:** **PASS**
- All four pretrained engines loaded inside `sentiment-mlops-backend` from `/app/models` (`startup_paths = true` for all 6 paths):
  - `sentiment`: `roberta-base-amazon-sst5-v3` (`v3.0.0`, fallback DistilBERT `v2.0.0`)
  - `absa`: `DeBERTa-v3-ABSA-Modular` (`v2.0.0`, `ate` + `alsc`)
  - `emotion`: `RoBERTa-GoEmotions-MultiLabel` (`v2.1.0-val-calibrated`)
  - `topic`: `all-MiniLM-L6-v2-HDBSCAN` (`v1.0.0`)

---

## 4. ABSA Version Mismatch Investigation

- **Root Cause Identified:**
  - `models/absa/alsc/model.safetensors` (`SHA-256: 27d95854735e5fb7`, modified `02-12-2026 21:21:54`) is a **different checkpoint** from `models/absa/alsc_v1_backup/model.safetensors` (`SHA-256: e7b98d0091307dcf`, modified `02-12-2026 19:32:30`), and `college_mini_project/backend/app/services/absa_service.py` (line 81) explicitly sets `self.model_version = "v2.0.0"`.
  - However, `models/absa/absa_metadata.json` was left stale at `"version": "v1.0.0"` (`2026-11-14`), causing `ABSAEngine` to report `v1.0.0` even though `v2.0.0` weights were loaded.
- **Fix Applied:** Updated `src/inference/engines.py` to detect `alsc_v1_backup` alongside `alsc/` and report `v2.0.0`. Rebuilt `backend` container and verified `/health` and `/api/v1/predict` (`engine="absa"`) now report `"model_version": "v2.0.0"`.

---

## 5. Docker Image Build Verification

- **Status:** **PASS**
- `docker compose build --no-cache` succeeded (`BUILD_EXIT=0`, `321.13 s`):
  - `sentiment-mlops-backend:latest` (`581 MB` content size, no model weights baked in)
  - `sentiment-mlops-frontend:latest` (`21 MB` content size)

---

## 6. Container Runtime Verification

- **Status:** **PASS**
- `docker compose ps`: `backend` (`Up (healthy)`, `:8000`), `frontend` (`:8080`), `prometheus` (`:9090`), `grafana` (`:3001->3000`).
- Read-only `/app/models:ro` verified (`touch /app/models/ro_test` -> `Read-only file system`).
- Missing-model safety verified (`test-nomodel` without `-v`: `/health` -> `degraded`, `/ready` -> `503`).
- Restart recovery (`docker compose restart backend`) recovered to `healthy` and served predictions.

---

## 7. API and Inference Verification (`four_engine_and_api_verification.json`)

- **Status:** **PASS**
- **Sentiment (`v3.0.0`):** Positive (`POSITIVE`, `0.9061`), Negative (`NEGATIVE`, `0.9076`), Neutral (`NEUTRAL`, `0.8866`), Mixed (`NEUTRAL`, `0.7084`), Empty (`422`).
- **ABSA (`v2.0.0`):** Multi-aspect laptop (`keyboard: POSITIVE 0.9768`, `trackpad: NEGATIVE 0.9862`, `battery life: NEGATIVE 0.9869`) & restaurant (`pasta: POSITIVE 0.9779`, `service: NEGATIVE 0.9855`).
- **Emotion (`v2.1.0-val-calibrated`):** Simultaneous anger + gratitude (`gratitude: 0.4786`, `anger: 0.4669`, `annoyance: 0.1788`).
- **Topic (`v1.0.0`):** 7-review batch with HTML tags -> `topic_count=3`; empty corpus -> `422`.
- **Unified (`engine="all"`):** Returned Sentiment + ABSA + Emotion in one call.

---

## 8. Security and Reliability Verification

- **Status:** **PASS** (with `pip-audit` verified in CI, **BLOCKED** locally by 60s timeout)
- Non-root container `appuser` (`UID 10001`), read-only `/app/models:ro`, `422` validation errors with `no_traceback_in_error: true`, zero hardcoded secrets.

---

## 9. Prometheus and Grafana Verification (`prometheus_grafana_verification.json`)

- **Status:** **PASS**
- Prometheus target `http://backend:8000/metrics` is `health: "up"`, actively scraping `sentiment_requests_total`.
- Grafana `11.3.0` (`database: "ok"`) provisioned `Prometheus` (`http://prometheus:9090`) and `SentimentAI Enterprise — MLOps Operational Dashboard` (`uid: sentimentai-mlops-v1`, 6 panels).

---

## 10. CI/CD and GHCR Verification (`github_actions_runs.json`)

| Workflow / Run | Commit | Status / Conclusion | Notes |
|---|---|---|---|
| CI (`49114924924`) | `96311b8` | **PASS** (`success`) | Lint, Pytest, `pip-audit`, Docker build & smoke passed |
| CD (`49115389487`) | `96311b8` | **FAIL** (`failure`) | Failed due to uppercase `Sentiment-mlops` in GHCR image name (fixed in `608aa0f`) |
| CI (`49119615778`) | `8b7c484` | **IN PROGRESS** | `Lint, Pytest & Security Audit` job **PASS** (`success`); Docker build job running |
| CD (post-`8b7c484`) & GHCR Pull | — | **NOT TESTED** | Pending `49119615778` completion; remote deploy disabled (`DEPLOY_ENABLED` unset) |

*Table 1: Actual GitHub Actions CI/CD Execution Status.*

---

## 11. Performance Benchmarks (`benchmark_fresh.json` & `docker_stats.txt`)

- **Host GPU (`1,020` synthetic samples, `batch_size=32`, `cuda:0`, MLflow Run `eec693e98928436cbf62f81aaac451a1`):**
  - End-to-End: `1.579 s` | **`646.04 samples/sec`** | **`1.548 ms/sample`**
  - Per-Batch (`N=32`): Mean `49.327 ms` | P50 `49.720 ms` | P95 `52.371 ms`
  - Per-Sample Amortized: P50 `1.555 ms` | P95 `1.637 ms`
- **Container Resource Usage (`docker stats --no-stream`):**
  - `backend`: `0.18%` CPU, `727.1 MiB` RAM | `grafana`: `0.07%` CPU, `55.13 MiB` RAM
  - `prometheus`: `0.10%` CPU, `20.61 MiB` RAM | `frontend`: `0.00%` CPU, `17.78 MiB` RAM

---

## 12. Automated Test Results

- **Ruff (`ruff check src tests scripts`):** **PASS** (`All checks passed!`)
- **Pytest (`pytest -v`):** **PASS** (`8 passed in 30.46s`, `pytest_final.txt`)

---

## 13. Screenshots and Evidence References

All machine-captured evidence is stored under `reports/evidence/final_audit/`. Browser UI screenshots (Grafana at `http://localhost:3001`, GitHub Actions UI, GHCR packages page) require manual browser capture.

---

## 14. Issues Discovered and Fixes Applied

1. **ABSA `v1.0.0` vs `v2.0.0` mismatch:** Fixed `ABSAEngine` in `src/inference/engines.py` to detect `alsc_v1_backup` and report `v2.0.0`.
2. **CD uppercase GHCR image name failure (`49115389487`):** Fixed in `cd.yml` (`adityahadagalle/sentiment-mlops/{backend,frontend}`).
3. **Grafana port `3000` conflict:** Remapped to `${GRAFANA_PORT:-3001}:3000` in `docker-compose.yml`.

---

## 15. Remaining Limitations

1. Remote CD deployment is unconfigured (`DEPLOY_ENABLED` / `DEPLOY_HOST` secrets not set).
2. `CI` run `49119615778` Docker job and subsequent `CD` GHCR push are still completing on GitHub Actions.
3. Browser UI screenshots must be captured manually from `http://localhost:3001` and GitHub Actions.

---

## 16. Final Production Readiness Verdict

**VERDICT: READY FOR COLLEGE MLOPS EVALUATION & DEMONSTRATION.**  
All four pretrained engines, Docker Compose stack, Prometheus/Grafana monitoring, automated tests, and GitHub push are live and verified.
