# Evidence Index (`reports/evidence/`)

This directory contains verified runtime outputs, test reports, benchmark artifacts, and screenshot capture placeholders for the **SentimentAI Enterprise — MLOps Platform**.

| # | Evidence Item | Status | File / Location | What It Demonstrates |
|---|---|---|---|---|
| 1 | GitHub Actions CI Run Screenshot | `PLACEHOLDER` | `[Capture from https://github.com/adityahadagalle/Sentiment-mlops/actions]` | Automated lint, pytest, `pip-audit`, and Docker build/smoke CI run |
| 2 | Docker Image Build Evidence | `PLACEHOLDER (Blocked Locally)` | `[Capture after starting Docker Desktop: docker compose build]` | Backend & Frontend Docker image creation (`//./pipe/dockerDesktopLinuxEngine` offline during session) |
| 3 | Docker Container Running Evidence | `PLACEHOLDER (Blocked Locally)` | `[Capture after: docker compose up -d && docker compose ps]` | All 4 containers (`backend`, `frontend`, `prometheus`, `grafana`) healthy |
| 4 | API Health Check Output | `CAPTURED` | [api_health_and_inference.json](api_health_and_inference.json) | Live `GET /health` response confirming all 4 engines active |
| 5 | Actual Inference Output | `CAPTURED` | [api_health_and_inference.json](api_health_and_inference.json) | Live `POST /api/v1/predict` responses for `sentiment` and `all` engines |
| 6 | Model Registry / Version Evidence | `CAPTURED` | [model_registry_manifest.json](model_registry_manifest.json) | 4-engine manifest with versions, architectures, devices & SHA-256 checksums |
| 7 | Inference Logs | `CAPTURED` | [inference_logs_sample.json](inference_logs_sample.json) | Structured per-request telemetry (`request_id`, `latency_ms`, `cpu_percent`, `memory_mb`) |
| 8 | Prometheus Metrics | `CAPTURED` | [prometheus_metrics_sample.txt](prometheus_metrics_sample.txt) | Real `/metrics` exposition output (`sentiment_requests_total`, `sentiment_engine_available`, etc.) |
| 9 | Grafana Dashboard Screenshot | `PLACEHOLDER (Blocked Locally)` | `[Capture at http://localhost:3000 after docker compose up]` | Provisioned dashboard ([sentimentai_mlops.json](../../monitoring/grafana/dashboards/sentimentai_mlops.json)) |
| 10 | Test Report | `CAPTURED` | [test_report.txt](test_report.txt) & [pytest_report.xml](pytest_report.xml) | Full `pytest -v` run (`8 passed`) + JUnit XML report |
| 11 | Latency Benchmark Results | `CAPTURED` | [latency_benchmark_results.json](latency_benchmark_results.json) | 1,020-sample synthetic benchmark (`574.66 samples/sec`, `P95=45.37 ms`, MLflow run `ee44e446f6324bcab5aa5cde2433fa86`) |
| 12 | Git Commit History | `CAPTURED` | [git_commit_history.txt](git_commit_history.txt) | Clean repository commit history without secrets or model weights |
