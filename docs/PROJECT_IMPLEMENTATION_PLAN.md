# SentimentAI MLOps Project Implementation Plan

**Repository:** `https://github.com/adityahadagalle/Sentiment-mlops`  
**Primary Model:** `roberta-base` (3-class sentiment: `NEGATIVE`, `NEUTRAL`, `POSITIVE`)  
**Datasets:** `SetFit/sst5` + `McAuley-Lab/Amazon-Reviews-2023` (`Software`, `All_Beauty`, `Digital_Music`, `Appliances`)

---

## Phase-by-Phase Execution Plan

1. **Phase 0 — Repository & Source Audit (Complete):**
   - Audit `Sentiment-mlops` (empty) and `college_mini_project` (preserved read-only).
   - Verify hardware (RTX 3050 4 GB VRAM, CUDA 12.4) and Docker (`29.7.2`).
   - Document baseline checkpoint `models/sentiment_roberta_v3_amazon_sst`.

2. **Phase 1 — Data Engineering (`src/data/`, `configs/data_config.yaml`):**
   - Implement configurable dataset acquisition (with preservation of approved held-out splits when available and full reproducible acquisition from Hugging Face `SetFit/sst5` and `McAuley-Lab/Amazon-Reviews-2023`).
   - Implement text cleaning (`NFKD`, HTML entity unescaping & tag stripping, URL/email removal, whitespace normalization, negation preservation).
   - Implement SHA-256 normalized fingerprinting for deduplication, conflicting-label resolution, and cross-split leakage detection (`train_val == 0`, `train_test == 0`, `val_test == 0`).
   - Implement schema validation, class/source distribution audit (`reports/dataset_audit.json`), and DVC tracking (`data/processed.dvc`).

3. **Phase 2 — Model Training & MLflow Experiment Tracking (`src/training/`, `configs/training_config.yaml`):**
   - Implement reproducible PyTorch + Transformers training with fixed seeds, GPU/CPU fallback, FP16 mixed precision, gradient accumulation, early stopping, class weighting / source-balanced sampling, and temperature scaling calibration fitted strictly on validation logits.
   - Log all runs to MLflow (`mlruns/`): parameters, per-epoch train/val loss, accuracy, precision, recall, Macro F1, Weighted F1, per-class F1, confusion matrices, duration, and model artifacts.
   - Run controlled `roberta-base` experiments varying learning rate, label smoothing, weight decay, max sequence length, and class weighting; select best checkpoint strictly by **Validation Macro F1**.
   - Preserve the imported original baseline checkpoint as `v1.0.0-baseline` (immutable) and register newly trained models as `v2.0.0+`.

4. **Phase 3 — Independent Evaluation & Quality Gates (`src/evaluation/`, `tests/test_model_quality.py`):**
   - Evaluate baseline and new candidate(s) on Combined, Amazon, and SST-5 held-out test sets (accuracy, precision, recall, Macro/Weighted F1, per-class F1, confusion matrix, ECE, Brier score, latency, model size, confidence distribution).
   - Run behavioral test suite (positive, negative, neutral, negation, sarcasm, mixed sentiment, comparative, long reviews, empty input, HTML/special chars).
   - Enforce automated promotion gates before registering a candidate as `production`.

5. **Phase 4 — Model & Data Versioning (`src/registry/`, `artifacts/`, `dvc.yaml`):**
   - Maintain immutable versioned model registry (`artifacts/registry.json` + MLflow Model Registry when supported) recording model version, architecture, dataset version/hash, MLflow run ID, Git SHA, hyperparameters, validation/test metrics, SHA-256 checkpoint checksum, and rollback pointers.

6. **Phase 5 — FastAPI Inference Service (`src/api/`, `src/inference/`, `tests/test_api.py`):**
   - Standalone FastAPI app with `GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch`, `GET /metrics`.
   - Singleton model loading at startup, validation-fitted temperature scaling, structured JSON logging, input validation, and error handling.

7. **Phase 6 — Docker Containerization (`Dockerfile`, `docker-compose.yml`, `.dockerignore`):**
   - Multi-stage or slim Python 3.11 image, non-root user, healthcheck, environment-based config, mounted model/registry volume.
   - Build image, start container, and run live API smoke tests.

8. **Phase 7 — GitHub Actions CI/CD (`.github/workflows/ci.yml`, `.github/workflows/cd.yml`):**
   - CI: checkout, Python 3.11, install deps, `ruff` lint, unit & integration tests, Docker build, `pip-audit` security check.
   - CD: trigger on successful CI on `main`, build & tag image (`sha-<short>`, semver), push to GHCR (`ghcr.io/adityahadagalle/sentiment-mlops`), verify image, conditional deploy with rollback note.

9. **Phase 8 — Monitoring & Drift Analysis (`src/monitoring/`, `reports/MONITORING_REPORT.md`):**
   - Prometheus metrics (`sentiment_requests_total`, `sentiment_request_errors_total`, `sentiment_prediction_latency_seconds`, `sentiment_predictions_by_class_total`, `sentiment_confidence_score`, `sentiment_validation_errors_total`).
   - Reference-vs-incoming data & prediction drift detector (PSI / JS divergence / length & confidence shift) with alert-only policy (no auto-retrain).

10. **Phase 9–12 — Orchestration, Full Testing, Final Technical Report & Presentation Evidence:**
    - Single CLI entrypoint (`src/pipeline.py` + `dvc.yaml`), full pytest verification, `reports/SENTIMENTAI_MLOPS_FINAL_REPORT.md`, `reports/RESULTS_SUMMARY.md`, `reports/REPRODUCIBILITY_GUIDE.md`, `docs/ARCHITECTURE.md`, `docs/DEPLOYMENT_GUIDE.md`, and `reports/presentation_evidence/`.
