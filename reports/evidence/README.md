# Evidence Index (`reports/evidence/`)

This directory contains verified runtime logs, test reports, benchmark outputs, and screenshot placeholders for the **SentimentAI Enterprise — MLOps Platform**.

| # | Evidence Item | Status | Artifact / Placeholder | What It Demonstrates |
|---|---|---|---|---|
| 1 | Backend test results | `CAPTURED` | [test_report.txt](test_report.txt), [pytest_report.xml](pytest_report.xml) | Full `pytest -v` run (`8 passed in 19.56s`) |
| 2 | Ruff lint results | `CAPTURED` | [ruff_lint_results.txt](ruff_lint_results.txt) | `ruff check src tests scripts` (`All checks passed!`) |
| 3 | Docker build output | `PLACEHOLDER (Docker Daemon Offline)` | `[Start Docker Desktop & run: docker compose build]` | Backend & Frontend image build logs |
| 4 | Running Docker containers | `PLACEHOLDER (Docker Daemon Offline)` | `[Run: docker compose up -d && docker compose ps]` | Healthy `backend`, `frontend`, `prometheus`, `grafana` containers |
| 5 | FastAPI Swagger UI | `PLACEHOLDER (Manual Screenshot)` | `[Open http://127.0.0.1:8000/docs while uvicorn is running]` | Interactive OpenAPI docs for all endpoints |
| 6 | Four-engine inference results | `CAPTURED` | [api_health_and_inference.json](api_health_and_inference.json) | Live `/health` and `/api/v1/predict` (`sentiment`, `all`) |
| 7 | MLflow experiment tracking | `CAPTURED` | [mlflow_tracking_evidence.json](mlflow_tracking_evidence.json), [latency_benchmark_results.json](latency_benchmark_results.json) | 1,020-sample synthetic benchmark logged to MLflow (`ee44e446f6324bcab5aa5cde2433fa86`) |
| 8 | Prometheus metrics | `CAPTURED` | [prometheus_metrics_sample.txt](prometheus_metrics_sample.txt) | Live `/metrics` exposition (`sentiment_requests_total`, `sentiment_engine_available`, CPU/RAM) |
| 9 | Grafana dashboard | `PLACEHOLDER (Docker Daemon Offline)` | `[Open http://localhost:3000 after docker compose up -d]` | Provisioned dashboard ([sentimentai_mlops.json](../../monitoring/grafana/dashboards/sentimentai_mlops.json)) |
| 10 | GitHub Actions CI/CD execution | `PLACEHOLDER (Requires Push to GitHub)` | `[Capture from https://github.com/adityahadagalle/Sentiment-mlops/actions]` | Automated lint, pytest, `pip-audit`, Docker build, GHCR push |
| 11 | GHCR published images | `PLACEHOLDER (Requires Push + CD Run)` | `[Capture from https://github.com/adityahadagalle?tab=packages]` | Published `backend` and `frontend` images |
| 12 | Model registry & inference logs | `CAPTURED` | [model_registry_manifest.json](model_registry_manifest.json), [inference_logs_sample.json](inference_logs_sample.json), [git_commit_history.txt](git_commit_history.txt) | SHA-256 4-engine manifest, structured logs & Git history |
