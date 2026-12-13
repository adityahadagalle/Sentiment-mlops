# Presentation Evidence Guide (5-Slide MLOps Deck + Appendix)

This directory organizes the verified code snippets, metrics tables, diagrams, and screenshot capture instructions for the 5-slide MLOps presentation.

---

## Slide 1: Project Overview & MLOps Architecture
- **Capture / Diagram:** Mermaid architecture diagram from [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md).
- **Key Points:**
  - 3-class sentiment classification (`NEGATIVE`, `NEUTRAL`, `POSITIVE`) with `roberta-base`.
  - Decoupled offline pipeline (Data -> MLflow Training -> Quality Gates -> Immutable Registry) and online FastAPI microservice.
- **Screenshot to Capture:** Repository directory tree + `docs/ARCHITECTURE.md` rendered Mermaid diagram.

## Slide 2: Dataset Engineering & Reproducibility
- **Capture / Evidence:** [reports/DATASET_ENGINEERING_REPORT.md](../DATASET_ENGINEERING_REPORT.md) and `data/processed.dvc`.
- **Key Numbers:**
  - `train`: 19,698 | `val`: 2,121 | `test`: 3,232 (`test_amazon`: 1,022, `test_sst`: 2,210).
  - Fingerprint leakage overlap: `train_val = 0`, `train_test = 0`, `val_test = 0`.
- **Screenshot to Capture:** Output of `python -m src.data.pipeline` and `dvc status` / `data/processed.dvc`.

## Slide 3: Model Versioning, Experiments & Tracking
- **Capture / Evidence:** [reports/EXPERIMENT_TRACKING_REPORT.md](../EXPERIMENT_TRACKING_REPORT.md) and `artifacts/registry.json`.
- **Command to Launch MLflow UI for Screenshot:**
  ```bash
  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
  ```
- **Screenshot to Capture:** MLflow Experiment comparison view (`sentiment-roberta-mlops`) showing per-epoch `val_macro_f1`, `train_loss`, `val_loss`, and parameters.

## Slide 4: Automated Testing & GitHub Actions CI
- **Capture / Evidence:** `.github/workflows/ci.yml` and `.github/workflows/cd.yml`.
- **Command to Run Local Test Suite for Screenshot:**
  ```bash
  ruff check src tests
  pytest -v
  ```
- **Screenshot to Capture:** GitHub Actions CI/CD workflow run page on `https://github.com/adityahadagalle/Sentiment-mlops/actions` + `pytest -v` terminal output.

## Slide 5: Docker Deployment, Monitoring & Lessons Learned
- **Capture / Evidence:** `Dockerfile`, `docker-compose.yml`, and [reports/MONITORING_REPORT.md](../MONITORING_REPORT.md).
- **Commands for Live Demo Screenshot:**
  ```bash
  docker compose up --build -d
  curl http://127.0.0.1:8000/health
  curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\": \"Not bad at all, works smoothly!\"}"
  curl http://127.0.0.1:8000/metrics
  ```
- **Screenshot to Capture:** `GET /health`, `POST /predict` JSON response, and `GET /metrics` Prometheus output.

---

## Final Slide Appendix (Not Counted Toward 5-Slide Limit)
- **GitHub Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`
- **Container Registry:** `ghcr.io/adityahadagalle/sentiment-mlops:latest`
- **Run Instructions:**
  ```bash
  git clone https://github.com/adityahadagalle/Sentiment-mlops.git
  cd Sentiment-mlops
  python -m src.pipeline run-all
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
  ```
