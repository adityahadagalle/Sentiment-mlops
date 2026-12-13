# SentimentAI MLOps — Monitoring & Observability Report

## 1. Operational Monitoring vs. Statistical Model-Quality Monitoring

| Dimension | Operational Monitoring (Implemented) | Statistical / Model-Quality Monitoring |
|---|---|---|
| **Focus** | Service health, availability, latency, throughput, resource utilization | Prediction distribution shift, confidence decay, calibration drift |
| **Signals** | `sentiment_requests_total`, `sentiment_errors_total`, `sentiment_prediction_latency_seconds`, `sentiment_engine_available`, `sentiment_process_cpu_percent`, `sentiment_process_memory_mb` | Mean confidence, `is_uncertain` rate (`< 0.60`), class distribution shift, PSI/JS divergence |
| **Alerting** | `ElevatedInferenceErrorRate` (`> 5%`), `HighInferenceLatencyP95` (`> 1.0s`), `PrimarySentimentEngineDown` | Alert-only drift checks (`src/monitoring/drift.py`); **never** triggers unsupervised auto-retraining |
| **Tools** | FastAPI `/metrics`, Prometheus (`monitoring/prometheus.yml`), Grafana (`sentimentai_mlops.json`) | Inference event log (`logs/inference_events.jsonl`), MLflow benchmark tracking |

---

## 2. Prometheus & Grafana Configuration

- **Scrape Target:** `backend:8000/metrics` every `15s` ([monitoring/prometheus.yml](../monitoring/prometheus.yml))
- **Alert Rules:** [monitoring/alerts.yml](../monitoring/alerts.yml)
  - `ElevatedInferenceErrorRate`: fires when 5m error ratio exceeds `5%` for `2m`.
  - `HighInferenceLatencyP95`: fires when P95 latency exceeds `1.0s` for `2m`.
  - `PrimarySentimentEngineDown`: fires when `sentiment_engine_available{engine="sentiment"} == 0` for `1m`.
- **Grafana Dashboard:** Provisioned automatically via [monitoring/grafana/provisioning/](../monitoring/grafana/provisioning/dashboards/dashboard.yml) and [sentimentai_mlops.json](../monitoring/grafana/dashboards/sentimentai_mlops.json).

---

## 3. Structured Request Telemetry (`InferenceTracker`)

Every `/api/v1/predict` and `/api/v1/predict/batch` call records a structured JSON event to `logs/inference_events.jsonl` and an in-memory ring buffer exposed at `GET /api/v1/mlops/overview` and `GET /api/v1/mlops/logs`:
- `request_id` (UUID), `timestamp` (UTC ISO-8601), `input_source`
- `engine_used`, `model_version`, `prediction`, `confidence`
- `latency_ms`, `status` (`success`/`error`), `error_details` (sanitized, no raw sensitive input)
- `cpu_percent`, `memory_mb`
