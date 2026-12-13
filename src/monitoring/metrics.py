"""Prometheus operational metrics for SentimentAI MLOps."""

from __future__ import annotations

import psutil
from prometheus_client import Counter as PromCounter
from prometheus_client import Gauge as PromGauge
from prometheus_client import Histogram as PromHistogram
from prometheus_client import generate_latest

REQUEST_COUNT = PromCounter(
    "sentiment_requests_total",
    "Total inference API requests",
    ["endpoint", "engine", "status"],
)
ERROR_COUNT = PromCounter(
    "sentiment_errors_total",
    "Total inference errors by engine and error type",
    ["engine", "error_type"],
)
PREDICTION_LATENCY = PromHistogram(
    "sentiment_prediction_latency_seconds",
    "Inference latency in seconds",
    ["engine"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
ENGINE_AVAILABILITY = PromGauge(
    "sentiment_engine_available",
    "Whether an inference engine is loaded and available (1=yes, 0=no)",
    ["engine", "model_version", "status"],
)
CPU_USAGE_GAUGE = PromGauge("sentiment_process_cpu_percent", "Host/process CPU utilization percent")
MEMORY_USAGE_GAUGE = PromGauge("sentiment_process_memory_mb", "Process RSS memory usage in MB")


def update_resource_gauges() -> None:
    try:
        proc = psutil.Process()
        MEMORY_USAGE_GAUGE.set(round(proc.memory_info().rss / (1024 * 1024), 2))
        CPU_USAGE_GAUGE.set(round(psutil.cpu_percent(interval=None), 2))
    except Exception:
        pass


def export_prometheus_metrics() -> bytes:
    update_resource_gauges()
    return generate_latest()
