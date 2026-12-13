# Docker Runtime Verification Report — SentimentAI MLOps

**Repository:** `C:\Users\adity\Downloads\Sentiment-mlops`  
**Verification Date:** 2026-12-13  
**Policy:** No model training, no checkpoint modifications, and strictly evidence-based reporting (`PASS` / `FAIL` / `BLOCKED` / `NOT TESTED`).

---

## 1. Executive Summary

Docker runtime verification was **blocked by the host Docker Desktop daemon**: while Docker CLI (`29.7.2`) and Docker Compose (`v5.4.0`) are installed and `docker compose config` + host-side model checkpoint validation (`scripts/validate_models.py`) **passed**, the Docker Linux Engine named pipe (`//./pipe/dockerDesktopLinuxEngine`) was unavailable. Attempting `docker desktop start` exited `0` (`✓ Starting Docker Desktop`), but `docker desktop status` subsequently reported `Could not retrieve status. Is Docker Desktop running?` and `docker compose build --no-cache` failed in `0.63 s` (`BUILD_EXIT=1`) due to the unavailable engine pipe. Consequently, **Docker runtime deployment is NOT yet verified** and requires starting Docker Desktop interactively on Windows.

---

## 2. Environment Details

- **Docker Client:** `29.7.2` (build `a7dcaa6`), context `desktop-linux`
- **Docker Compose:** `v5.4.0`
- **Docker Desktop Executable:** `C:\Users\adity\AppData\Local\Programs\DockerDesktop\Docker Desktop.exe`
- **WSL2 Status (`wsl --status`):** `Default Distribution: Ubuntu`, `Default Version: 2`
- **Docker Engine (`docker info`):** `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.`
- **Pretrained Model Checkpoints (`scripts/validate_models.py`):** **PASS** against `C:\Users\adity\Downloads\sentiment-intelligence-platform-main\models`:
  - `sentiment_primary (RoBERTa v3)` — `[OK]`
  - `absa (DeBERTa-v3 ATE + ALSC)` — `[OK]`
  - `emotion (RoBERTa-GoEmotions)` — `[OK]`
  - `topic (all-MiniLM-L6-v2)` — `[OK]`
  - `sentiment_fallback (DistilBERT v2)` — `[OK]`

---

## 3. Docker Configuration Validation

- **Command Executed:**
  ```powershell
  $env:MODEL_BASE_DIR="../sentiment-intelligence-platform-main/models"
  docker compose config
  ```
- **Result:** **PASS** — Resolved `name: sentiment-mlops`, all 4 services (`backend`, `frontend`, `prometheus`, `grafana`), environment variables (`MODEL_BASE_DIR=/app/models`, `ARTIFACTS_DIR=/app/artifacts`, `PORT=8000`), `backend` healthcheck (`urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)`), `service_healthy` dependencies, and volumes.

---

## 4. Backend and Frontend Image Build Results

- **Command Executed:** `docker compose build --no-cache`
- **Duration:** `0.63 s` (`BUILD_EXIT=1`)
- **Result:** **BLOCKED** (both `sentiment-mlops-backend:latest` and `sentiment-mlops-frontend:latest`).
- **Observed Error:**
  ```text
  Image sentiment-mlops-frontend:latest Building
  Image sentiment-mlops-backend:latest Building
  failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; check if the path is correct and if the daemon is running: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
  ```

---

## 5. Container Startup Results

- **Command:** `docker compose up -d` / `docker compose ps`
- **Result:** **BLOCKED** — Cannot create or start containers while Docker Engine is offline.

---

## 6. Health and Readiness Endpoint Results

- **Containerized `/health` (`http://localhost:8000/health`):** **BLOCKED** (container not started).
- **Containerized `/ready` (`http://localhost:8000/ready`):** **BLOCKED** (container not started).
- **Containerized `/metrics` (`http://localhost:8000/metrics`):** **BLOCKED** (container not started).
- **Containerized Frontend (`http://localhost:8080`):** **BLOCKED** (container not started).
- *(Note: Host-side FastAPI `TestClient` verification previously passed outside Docker, which does not substitute for containerized verification.)*

---

## 7. Actual Four-Engine Inference Results (Inside Containers)

- **Sentiment, ABSA, Emotion, Topic inside containers:** **BLOCKED** — Containers did not start due to Docker Engine unavailability.

---

## 8. Model Volume Verification

- **Host-Side Checkpoint Validation:** **PASS** (`scripts/validate_models.py` exited `0`).
- **Container Bind-Mount Verification (`/app/models:ro`):** **BLOCKED** — Configuration validated via `docker compose config`, but live mount inside running `backend` container could not be inspected.

---

## 9. Monitoring Verification (Inside Containers)

- **Prometheus (`http://localhost:9090`):** **BLOCKED** — Container not started.
- **Grafana (`http://localhost:3000`):** **BLOCKED** — Container not started.

---

## 10. Restart and Persistence Tests

- **Container Restart Recovery (`docker compose restart backend`):** **BLOCKED**.
- **Persistent Volumes (`prometheus_data`, `grafana_data`, `./artifacts`, `./logs`):** **BLOCKED**.

---

## 11. Container Logs and Errors

- No container logs were generated because `docker compose up -d` could not run.
- Host Docker daemon error observed: `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.`

---

## 12. Failed or Blocked Tests and Their Causes

All 13 blocked items share a single external root cause: **Docker Desktop's Linux Engine daemon (`dockerDesktopLinuxEngine`) did not start/remain active in this Windows session.**

**Exact Steps to Start Docker Desktop on Windows:**
1. Open **Docker Desktop** from the Windows Start Menu (or run `"$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe"` in an interactive Windows desktop session).
2. Accept any UAC / WSL2 prompts and wait until the Docker Desktop UI shows **Engine running**.
3. Confirm with `docker info` (should display `Server: Docker Engine - Community`).
4. Run `python scripts/validate_models.py` followed by `docker compose build --no-cache` and `docker compose up -d`.

---

## 13. Test Results Summary Table

| Test | Result | Evidence | Remarks |
|---|---|---|---|
| Docker Engine | **BLOCKED** | `docker info` / `docker desktop status` | `//./pipe/dockerDesktopLinuxEngine` not found |
| Compose validation | **PASS** | `docker compose config` output | All 4 services, env vars, volumes & healthcheck resolved |
| Backend image build | **BLOCKED** | `docker compose build --no-cache` (`0.63s`, exit `1`) | Blocked by offline Docker Engine |
| Frontend image build | **BLOCKED** | `docker compose build --no-cache` (`0.63s`, exit `1`) | Blocked by offline Docker Engine |
| Container startup | **BLOCKED** | Not started | Blocked by offline Docker Engine |
| Backend health | **BLOCKED** | `http://localhost:8000/health` | Container not running |
| Backend readiness | **BLOCKED** | `http://localhost:8000/ready` | Container not running |
| Frontend | **BLOCKED** | `http://localhost:8080` | Container not running |
| Four-engine inference | **BLOCKED** | Containerized inference | Container not running |
| Prometheus | **BLOCKED** | `http://localhost:9090` | Container not running |
| Grafana | **BLOCKED** | `http://localhost:3000` | Container not running |
| Model volume mount | **BLOCKED** | `validate_models.py` passed on host | Live `/app/models` container mount unverified |
| Restart recovery | **BLOCKED** | Containerized restart | Container not running |
| Persistent volumes | **BLOCKED** | `prometheus_data` / `grafana_data` | Containers not running |

---

## 14. Final Assessment and Remaining Actions

- **Docker configuration is present:** **YES** (`Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `.dockerignore`, `frontend/nginx.conf`, `monitoring/`).
- **Docker images build successfully:** **NOT VERIFIED (BLOCKED)**.
- **Containers start successfully:** **NOT VERIFIED (BLOCKED)**.
- **Application works inside containers:** **NOT VERIFIED (BLOCKED)**.
- **Pretrained models load successfully inside containers:** **NOT VERIFIED (BLOCKED)** (host-side checkpoints verified `OK`).
- **Monitoring works inside containers:** **NOT VERIFIED (BLOCKED)**.

**Totals:** `PASS = 1` | `FAIL = 0` | `BLOCKED = 13` | `NOT TESTED = 0`
