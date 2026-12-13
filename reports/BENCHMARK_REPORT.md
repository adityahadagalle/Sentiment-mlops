# Inference Benchmark Report (Synthetic Evaluation Dataset)

> **Dataset Notice:** Generated from fixed synthetic review templates (`SYNTHETIC_BENCHMARK_ONLY`). Clearly distinguished from real-world customer data and never used for model training.

- **Total Samples:** 1020 (`batch_size=32`)
- **Primary Sentiment Model:** `roberta-base-amazon-sst5-v3` (`v3.0.0`)
- **Runtime Device:** `cuda:0`
- **MLflow Run ID:** `eec693e98928436cbf62f81aaac451a1`
- **End-to-End Throughput:** `646.04 samples/sec` (`1.579 s` total)
- **Per-Sample Latency:** End-to-End Avg `1.548 ms` | Amortized P50 `1.555 ms` | Amortized P95 `1.637 ms`
- **Per-Batch Latency (N=32):** Mean `49.327 ms` | P50 `49.72 ms` | P95 `52.371 ms`
- **Mean Confidence:** `0.8723` (Uncertain rate: `0.002`)
- **Predicted Distribution:** `{'POSITIVE': 510, 'NEGATIVE': 340, 'NEUTRAL': 170}`
