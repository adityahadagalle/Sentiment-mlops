# SentimentAI Enterprise — MLOps Platform

**Institution:** New Horizon College of Engineering — Department of Artificial Intelligence & Machine Learning  
**Subject:** Machine Learning Operations (MLOps)  
**Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`  
**Source Application:** `https://github.com/adityahadagalle/college_mini_project`

> **No-Training Policy:** This project demonstrates end-to-end MLOps engineering around the **four existing pretrained inference engines** without training, fine-tuning, or modifying any model weights.

---

## 1. Project Overview

SentimentAI Enterprise is a multi-engine NLP platform for customer review intelligence. This repository implements the production MLOps layer around its four pretrained engines:
1. **Sentiment Analysis (`sentiment`):** RoBERTa-base (`v3.0.0`, DistilBERT `v2.0.0` fallback)
2. **Aspect-Based Sentiment Analysis (`absa`):** Two-stage DeBERTa-v3 (`v1.0.0`, ATE + ALSC)
3. **Emotion Detection (`emotion`):** RoBERTa-GoEmotions 28-class multi-label (`v1.0.0`)
4. **Topic Discovery (`topic`):** `all-MiniLM-L6-v2` embeddings + HDBSCAN (`v1.0.0`)

---

## 2. Architecture

```mermaid
flowchart LR
    UI["MLOps Dashboard (Nginx :8080)"] -->|/api, /health, /metrics| API["FastAPI 4-Engine Service (:8000)"]
    API --> S["Sentiment: RoBERTa v3"]
    API --> A["ABSA: DeBERTa-v3"]
    API --> E["Emotion: RoBERTa-GoEmotions"]
    API --> T["Topic: all-MiniLM-L6-v2 + HDBSCAN"]
    API --> REG["Model Manifest (artifacts/model_manifest.json)"]
    API --> LOG["InferenceTracker (logs/inference_events.jsonl)"]
    API --> PROM["Prometheus (:9090) + Alerts"] --> GRAF["Grafana (:3000)"]
```

---

## 3. Technology Stack

- **Inference & ML:** Python 3.11, PyTorch `2.6.0`, Hugging Face Transformers `5.23.0`, Scikit-learn, NumPy
- **Serving & Validation:** FastAPI, Uvicorn, Pydantic v2 / `pydantic-settings`
- **Versioning & Tracking:** Custom 4-Engine Model Manifest (`SHA-256`), MLflow `3.18.1` (inference benchmarks & artifacts), `psutil`
- **Observability:** Prometheus `v2.55.1`, Grafana `11.3.0`, `prometheus-client`, `python-json-logger`
- **Containers & CI/CD:** Docker, Docker Compose, Nginx `1.27-alpine`, GitHub Actions, GitHub Container Registry (GHCR)
- **Quality & Security:** Pytest, HTTPX, Ruff, `pip-audit`

---

## 4. Prerequisites

- Python `3.11` (`uv` recommended)
- Pretrained model checkpoints in `../sentiment-intelligence-platform-main/models/` (or configured via `MODEL_BASE_DIR`)
- Docker Desktop / Docker Engine + Docker Compose (for containerized stack)

---

## 5. Local & Model Setup (Reproducible on Any Machine)

Model weights are **excluded from Git** via `.gitignore`. Place the four pretrained checkpoints under `./models/` (or set `MODEL_BASE_DIR` in `.env`):

### Windows Setup (PowerShell)
```powershell
git clone https://github.com/adityahadagalle/Sentiment-mlops.git
cd Sentiment-mlops
Copy-Item .env.example .env

# Option A: Copy checkpoints from an existing local college_mini_project folder into ./models/
.\scripts\setup_models.ps1 -SourceDir "..\sentiment-intelligence-platform-main\models"

# Option B: Or point MODEL_BASE_DIR in .env to an existing models folder, then validate:
python scripts/validate_models.py

# Create Python 3.11 environment and install dependencies
uv venv .venv --python 3.11
.venv\Scripts\activate
uv pip install --index-strategy unsafe-best-match -r requirements-dev.txt

# Start FastAPI backend
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

---

## 6. Docker Setup

Validate `MODEL_BASE_DIR` before starting Docker Compose:
```powershell
# Pre-flight model checkpoint check (exits non-zero with clear error if weights are missing)
python scripts/validate_models.py

# Build and start Backend (:8000), MLOps UI (:8080), Prometheus (:9090), Grafana (:3000)
docker compose up --build -d
docker compose ps
```

Model weights are bind-mounted read-only from `${MODEL_BASE_DIR:-./models}` into `/app/models` inside the container rather than baked into the image.

---

## 7. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness and per-engine status |
| `GET` | `/ready` | Readiness probe (startup paths + primary sentiment check) |
| `GET` | `/metrics` | Prometheus exposition metrics |
| `POST` | `/api/v1/predict` | Single-text inference (`sentiment`, `absa`, `emotion`, `all`) |
| `POST` | `/api/v1/predict/batch` | Batch inference (`sentiment` or `topic`) |
| `GET` | `/api/v1/mlops/overview` | Registered 4-engine manifest, live status & aggregate metrics |
| `GET` | `/api/v1/mlops/logs` | Recent structured inference request logs |

---

## 8. CI/CD Workflow

- **CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)):** Runs on `push`/`pull_request` to `main` — Ruff lint, Pytest + JUnit XML artifact upload, `pip-audit`, Docker image build for backend & frontend, and container `/health` + `/metrics` smoke test.
- **CD ([.github/workflows/cd.yml](.github/workflows/cd.yml)):** Runs after successful `CI` on `main` — builds & pushes versioned (`sha-<sha>`, `v1.0.0`, `latest`) images to `ghcr.io/adityahadagalle/sentiment-mlops/{backend,frontend}` and conditionally deploys when `vars.DEPLOY_ENABLED == 'true'` and `secrets.DEPLOY_HOST` are configured.

---

## 9. Monitoring Setup

- **Prometheus:** Scrapes `backend:8000/metrics` every `15s` ([monitoring/prometheus.yml](monitoring/prometheus.yml)); evaluates error-rate (`>5%`), P95 latency (`>1.0s`), and engine-down alerts ([monitoring/alerts.yml](monitoring/alerts.yml)).
- **Grafana:** Auto-provisioned datasource and dashboard ([sentimentai_mlops.json](monitoring/grafana/dashboards/sentimentai_mlops.json)) on `http://localhost:3000` (`admin`/`admin`).

---

## 10. Testing Commands

```bash
ruff check src tests
pytest -v
python -m src.benchmark.run_benchmark --samples 1020 --batch-size 32
```

---

## 11. Deployment Instructions

See [deployment/README.md](deployment/README.md) and [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) for GHCR pull/deploy commands and `deployment/rollback.sh` rollback procedures.
