# Initial Repository & Source Project Audit

**Audit Date:** 2026-12-13  
**Target MLOps Repository:** `https://github.com/adityahadagalle/Sentiment-mlops` (`C:\Users\adity\Downloads\Sentiment-mlops`)  
**Source Application Repository:** `https://github.com/adityahadagalle/college_mini_project` (`C:\Users\adity\Downloads\sentiment-intelligence-platform-main`)  

---

## 1. Target Repository (`Sentiment-mlops`) Inspection

- **Git Remote:** `origin -> https://github.com/adityahadagalle/Sentiment-mlops.git`
- **Initial State:** Empty repository (`git ls-remote` returned empty; `git clone` warned of empty repository).
- **Branches / History:** No prior commits, no branches, no tags, no CI/CD workflows, no DVC/MLflow configuration.
- **Action:** All MLOps engineering, data pipelines, training experiments, evaluation, FastAPI inference service, Dockerfiles, CI/CD workflows, monitoring, and documentation will be built cleanly inside `Sentiment-mlops` without modifying `college_mini_project`.

---

## 2. Source Application Repository (`college_mini_project`) Inspection

- **Local Path:** `C:\Users\adity\Downloads\sentiment-intelligence-platform-main`
- **Git Remote:** `origin -> https://github.com/adityahadagalle/college_mini_project.git`
- **Branch:** `main`
- **Recent Git History:**
  - `a2cdc28` — `feat: four-engine generalization, RoBERTa v3 sentiment integration, and Phase 3-7 verification`
  - `5afd8bc` — `feat: rigorous multi-epoch training pipeline on balanced Amazon + SST-2/5 with exhaustive test metrics`
  - `5c85b7d` — `feat: complete end-to-end enterprise sentiment intelligence platform (Phases 0-6)`
- **Four NLP Engines in Original Application:**
  1. **Sentiment Analysis:** `roberta-base` (`models/sentiment_roberta_v3_amazon_sst`, fallback `models/sentiment_distilbert_v2_amazon_sst`)
  2. **Aspect-Based Sentiment Analysis (ABSA):** DeBERTa (`models/absa/`)
  3. **Emotion Detection:** RoBERTa-GoEmotions (`models/emotion/`)
  4. **Topic Discovery:** MiniLM + HDBSCAN (`models/topics/`)

---

## 3. Accessible Artifacts & Baseline Sentiment Model Verification

All primary sentiment artifacts in `college_mini_project` were verified on disk:

### 3.1 Existing RoBERTa Baseline Checkpoint
- **Path:** `models/sentiment_roberta_v3_amazon_sst/`
- **Files Verified:**
  - `model.safetensors` (498,615,900 bytes)
  - `config.json` (886 bytes) — `RobertaForSequenceClassification`, `hidden_size: 768`, `num_hidden_layers: 12`, `num_attention_heads: 12`, `id2label: {"0": "NEGATIVE", "1": "NEUTRAL", "2": "POSITIVE"}`, `transformers_version: "5.23.0"`
  - `tokenizer.json` (3,809,101 bytes), `tokenizer_config.json` (405 bytes)
  - `calibration_config.json` (237 bytes)
  - `training_summary.json` (1,635 bytes)
  - `val_logits.npz` (42,930 bytes)
- **Baseline Training Configuration (`training_summary.json`):**
  - `exp_name`: `p2_roberta_base`
  - `model_name`: `roberta-base`
  - `loss_type`: `ce`, `label_smoothing`: `0.05`
  - `lr`: `2e-05`, `epochs`: `3`, `batch_size`: `8`, `grad_accum`: `4` (effective batch size 32), `max_length`: `192`
  - `source_balanced`: `true`
  - `best_epoch`: `3`, `elapsed_seconds`: `1082.3`
- **Previously Reported Baseline Metrics (`training_summary.json`, `calibration_config.json`, `PHASE2_FINAL_REPORT.md`):**
  - **Validation (`N = 2,121`):** Accuracy `0.7718`, Macro F1 `0.7521` (NEG `0.8011`, NEU `0.5931`, POS `0.8622`)
  - **Calibration (`calibration_config.json`):** Temperature `1.3242`, `uncertainty_threshold: 0.6`, Val ECE `0.0795 -> 0.0340`, Val Brier `0.3396 -> 0.3280`
  - **Previously Reported Combined Test (`N = 3,232`):** Accuracy `0.7812`, Macro F1 `0.7484`, Weighted F1 `0.7800`, ECE `0.0362`, Brier `0.3079`
  - **Previously Reported Amazon Test (`N = 1,022`):** Accuracy `0.8063`, Macro F1 `0.8073`
  - **Previously Reported SST-5 Test (`N = 2,210`):** Accuracy `0.7697`, Macro F1 `0.6929`

> **Baseline Policy:** `models/sentiment_roberta_v3_amazon_sst` is preserved untouched as the existing baseline. Its previously reported metrics are treated strictly as baseline reference figures, not guaranteed outcomes of new experiments.

### 3.2 Existing Dataset Pipeline & Processed Splits
- **Pipeline Scripts:**
  - `backend/app/datasets/preprocessor.py` (`TextPreprocessor` with `NEGATION_WHITELIST`, NFKD unicode normalization, HTML/URL/email stripping, whitespace normalization)
  - `backend/app/datasets/amazon_sst_pipeline.py` (v1: SetFit/sst5 + McAuley-Lab/Amazon-Reviews-2023 categories `Software`, `All_Beauty`, `Digital_Music`, `Appliances`)
  - `backend/app/datasets/amazon_sst_phase2_pipeline.py` (v2: preserved v1 `val.jsonl`, `test.jsonl`, `test_amazon.jsonl`, `test_sst.jsonl`; expanded train by +3,000 real-rating Amazon reviews to `N = 19,698`)
- **Verified Processed Data (`data/processed_sentiment_v2/`):**
  - `train.jsonl` (6,725,927 bytes, 19,698 records)
  - `val.jsonl` (690,605 bytes, 2,121 records)
  - `test.jsonl` (885,735 bytes, 3,232 records)
  - `test_amazon.jsonl` (469,028 bytes, 1,022 records)
  - `test_sst.jsonl` (416,707 bytes, 2,210 records)
  - `dataset_audit_v2.json` (`leakage_overlap_counts`: `train_val: 0`, `train_test: 0`, `val_test: 0`)

---

## 4. Hardware & Software Environment Verified

- **OS:** Windows
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- **Python (Isolated MLOps venv):** Python 3.11.18 (`uv` managed)
- **PyTorch / Transformers (Verified in original `.venv`):** `torch 2.6.0+cu124` (`cuda: True`), `transformers 5.23.0`, `datasets 5.2.0`
- **Containerization:** Docker `29.7.2` installed and available locally.
- **GitHub CLI (`gh`):** Not installed locally (standard `git` push/pull is configured).

---

## 5. Gaps Identified & MLOps Requirements

The original `college_mini_project` demonstrated strong ML modeling, but lacked dedicated MLOps infrastructure:
1. No MLflow experiment tracking or model registry.
2. No DVC data/pipeline versioning.
3. No immutable model version registry with checksums, dataset versions, Git SHAs, and rollback metadata.
4. No standalone, decoupled FastAPI inference microservice with Prometheus `/metrics`, structured JSON logging, and drift analysis.
5. No Docker containerization (`Dockerfile`, `docker-compose.yml`, non-root user, healthcheck) for the standalone sentiment service.
6. No GitHub Actions CI/CD pipelines (`.github/workflows/ci.yml`, `cd.yml`) with GHCR publishing.
7. No automated promotion quality gates blocking promotion on behavioral/leakage/API failures.
