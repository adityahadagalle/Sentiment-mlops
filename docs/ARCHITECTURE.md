# SentimentAI MLOps Architecture

## 1. System Overview

The SentimentAI MLOps platform separates **offline data engineering, training, evaluation, and registry management** from **online FastAPI model serving and observability**.

```mermaid
flowchart LR
    subgraph Data["Phase 1: Data Engineering"]
        HF["SetFit/sst5 + Amazon Reviews 2023"] --> Pre["TextPreprocessor (HTML, NFKD, Negations)"]
        Pre --> Val["SHA-256 Fingerprint Deduplication & Leakage Check"]
        Val --> Splits["data/processed/ (train, val, test, test_amazon, test_sst)"]
    end

    subgraph Train["Phase 2: Training & MLflow"]
        Splits --> Exp["Controlled Experiments (roberta-base, FP16)"]
        Exp --> MLF["MLflow Tracking (SQLite + Artifacts)"]
        Exp --> Cal["Validation-Only Temperature Scaling"]
    end

    subgraph Gate["Phase 3-4: Evaluation & Registry"]
        Cal --> Eval["Held-out Eval + 10-Category Behavioral Suite"]
        Eval --> QG{"Quality Gates Passed?"}
        QG -- Yes --> Reg["Immutable Model Registry (artifacts/registry.json)"]
        QG -- No --> Hold["Retain Existing Production / Baseline"]
    end

    subgraph Serve["Phase 5-8: Serving, Docker & Monitoring"]
        Reg --> API["FastAPI Inference Service (Singleton Predictor)"]
        API --> Prom["Prometheus /metrics & JSON Telemetry"]
        API --> Drift["PSI & JS Divergence Drift Analyzer (Alert-Only)"]
    end
```

## 2. Repository Structure

```text
Sentiment-mlops/
├── .github/workflows/
│   ├── ci.yml                  # Lint, unit/API tests, pip-audit, Docker build & smoke test
│   └── cd.yml                  # GHCR build/push (SHA + SemVer) & conditional deploy
├── configs/
│   ├── data_config.yaml        # Dataset sources, preprocessing & split ratios
│   └── training_config.yaml    # MLflow URI, roberta-base experiment matrix
├── data/
│   ├── README.md               # Dataset documentation
│   └── processed/              # DVC-tracked JSONL splits (gitignored)
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEPLOYMENT_GUIDE.md
│   └── PROJECT_IMPLEMENTATION_PLAN.md
├── reports/                    # Audits, evaluation reports, final report & slides evidence
├── src/
│   ├── api/                    # FastAPI app & Pydantic schemas
│   ├── data/                   # Preprocessing, validation, leakage & pipeline
│   ├── evaluation/             # Held-out evaluation, behavioral suite & promotion gates
│   ├── inference/              # Standalone singleton SentimentPredictor
│   ├── monitoring/             # Prometheus metrics & PSI/JS drift detection
│   ├── registry/               # Immutable versioned model registry with rollback
│   ├── training/               # PyTorch + Transformers trainer, calibration & experiments
│   └── pipeline.py             # Single reproducible CLI orchestrator
├── tests/                      # Data, monitoring, API integration & model quality tests
├── Dockerfile                  # Non-root production inference image
├── docker-compose.yml          # Containerized service with persistent artifacts volume
└── dvc.yaml                    # Reproducible DVC pipeline stages
```

## 3. Design Principles

1. **Zero Data Leakage:** SHA-256 alphanumeric fingerprints guarantee zero overlap between `train`, `val`, and `test`.
2. **Strict Split Isolation:** `test.jsonl`, `test_amazon.jsonl`, and `test_sst.jsonl` are never used for training, hyperparameter tuning, early stopping, or temperature scaling.
3. **Immutable Model Versioning & Rollback:** Every registered model has a unique semantic version, SHA-256 weight checksum, Git commit SHA, MLflow run ID, and dataset version. Previous production versions (`v1.0.0-baseline`) remain intact for instant rollback.
4. **Automated Promotion Gates:** Models are promoted to `production` only after passing validation Macro F1, held-out test Macro F1/Accuracy/ECE, behavioral checks, and API integration tests.
5. **Alert-Only Drift Policy:** Drift detection (`src/monitoring/drift.py`) raises alerts without triggering unsupervised automatic retraining.
