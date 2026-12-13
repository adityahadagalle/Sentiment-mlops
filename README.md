# SentimentAI Enterprise — MLOps Platform

**College:** New Horizon College of Engineering — Department of Artificial Intelligence & Machine Learning  
**Subject:** Machine Learning Operations (MLOps)  
**Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`  
**Source Application:** `https://github.com/adityahadagalle/college_mini_project`

> **No-Training Policy:** This repository demonstrates end-to-end MLOps engineering around the **four existing pretrained inference engines** without training, fine-tuning, or modifying any model weights.

---

## 1. Registered Pretrained Inference Engines (`artifacts/model_manifest.json`)

| Engine | Model Name | Version | Architecture | Runtime Device | Status |
|---|---|---|---|---|---|
| `sentiment` | `roberta-base-amazon-sst5-v3` | `v3.0.0` | `RobertaForSequenceClassification` | `cuda:0` / `cpu` | `active` (fallback: DistilBERT `v2.0.0`) |
| `absa` | `DeBERTa-v3-ABSA-Modular` | `v1.0.0` | `DebertaV2ForTokenClassification` + `DebertaV2ForSequenceClassification` | `cuda:0` / `cpu` | `active` |
| `emotion` | `RoBERTa-GoEmotions-MultiLabel` | `v1.0.0` | `RobertaForSequenceClassification` (28 labels) | `cuda:0` / `cpu` | `active` |
| `topic` | `all-MiniLM-L6-v2-HDBSCAN` | `v1.0.0` | `BertModel` + `HDBSCAN` | `cpu` | `active` |

---

## 2. Quick Start

```bash
# 1. Environment setup
git clone https://github.com/adityahadagalle/Sentiment-mlops.git
cd Sentiment-mlops
cp .env.example .env
uv venv .venv --python 3.11
.venv\Scripts\activate
uv pip install --index-strategy unsafe-best-match -r requirements-dev.txt

# 2. Run 1,020-sample synthetic inference benchmark + MLflow metadata logging
python -m src.benchmark.run_benchmark --samples 1020 --batch-size 32

# 3. Run automated tests & linter
ruff check src tests
pytest -v

# 4. Start FastAPI inference service
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 5. Start full containerized stack (Backend + MLOps UI + Prometheus + Grafana)
docker compose up --build -d
```

---

## 3. Endpoints & Ports

- **FastAPI Backend (`:8000`):** `/health`, `/ready`, `/metrics`, `/api/v1/predict`, `/api/v1/predict/batch`, `/api/v1/mlops/overview`, `/api/v1/mlops/logs`
- **MLOps Demonstration UI (`:8080`):** Nginx-served dashboard (`frontend/index.html`)
- **Prometheus (`:9090`):** Scrapes `/metrics` every 15s (`monitoring/prometheus.yml`, `monitoring/alerts.yml`)
- **Grafana (`:3000`):** Auto-provisioned dashboard (`monitoring/grafana/dashboards/sentimentai_mlops.json`)

---

## 4. Documentation

- [Initial Repository Audit](reports/INITIAL_REPOSITORY_AUDIT.md)
- [Final MLOps Technical Report](reports/SENTIMENTAI_MLOPS_FINAL_REPORT.md)
- [Benchmark Report](reports/BENCHMARK_REPORT.md)
- [Monitoring Report](reports/MONITORING_REPORT.md)
- [Architecture Guide](docs/ARCHITECTURE.md)
- [Deployment Guide](docs/DEPLOYMENT_GUIDE.md)
- [Presentation Evidence Guide](reports/presentation_evidence/README.md)
