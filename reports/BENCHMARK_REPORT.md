# Inference Benchmark Report (Synthetic Evaluation Dataset)

> **Dataset Notice:** Generated from fixed synthetic review templates (`SYNTHETIC_BENCHMARK_ONLY`). Clearly distinguished from real-world customer data and never used for model training.

- **Total Samples:** 1020 (`batch_size=32`)
- **Primary Sentiment Model:** `roberta-base-amazon-sst5-v3` (`v3.0.0`)
- **Runtime Device:** `cuda:0`
- **MLflow Run ID:** `21ba8252cab44e86af091ce06911c6fe`
- **End-to-End Throughput:** `714.54 samples/sec` (`1.427 s` total)
- **Per-Sample Latency:** End-to-End Avg `1.4 ms` | Amortized P50 `1.355 ms` | Amortized P95 `1.434 ms`
- **Per-Batch Latency (N=32):** Mean `44.599 ms` | P50 `43.239 ms` | P95 `45.876 ms`
- **Mean Confidence:** `0.8723` (Uncertain rate: `0.002`)
- **Predicted Distribution:** `{'POSITIVE': 510, 'NEGATIVE': 340, 'NEUTRAL': 170}`
