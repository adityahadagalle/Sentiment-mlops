# Reproducibility Guide

## 1. Environment Setup

```bash
git clone https://github.com/adityahadagalle/Sentiment-mlops.git
cd Sentiment-mlops

# Create Python 3.11 virtual environment and install pinned dependencies
uv venv .venv --python 3.11
.venv\Scripts\activate  # Linux/macOS: source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r requirements-dev.txt
```

## 2. Single-Command Pipeline Execution

```bash
# Run all stages in order: data prep -> training -> evaluation/gates -> docker build
python -m src.pipeline run-all
```

Or run individual stages:
```bash
# Stage 1: Data acquisition, cleaning, deduplication, leakage check & audit
python -m src.pipeline prepare-data

# Stage 2: Controlled RoBERTa training experiments + MLflow tracking + validation calibration
python -m src.pipeline train

# Stage 3: Held-out evaluation (Combined, Amazon, SST-5) + behavioral suite + quality gates
python -m src.pipeline evaluate

# Stage 4: Build production Docker image
python -m src.pipeline build-docker
```

## 3. Inspecting MLflow Experiments

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

## 4. Running Automated Tests & Linting

```bash
ruff check src tests
pytest -v
```
