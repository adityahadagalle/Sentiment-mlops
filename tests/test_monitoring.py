"""Monitoring, inference tracking, and Prometheus metrics tests."""

from __future__ import annotations

from pathlib import Path

from src.monitoring.metrics import (
    ENGINE_AVAILABILITY,
    PREDICTION_LATENCY,
    REQUEST_COUNT,
    export_prometheus_metrics,
)
from src.tracking.inference_tracker import InferenceTracker


def test_inference_tracker_and_prometheus_export(tmp_path: Path) -> None:
    tracker = InferenceTracker(log_path=tmp_path / "events.jsonl")
    ev1 = tracker.record_event("sentiment", "v3.0.0", 12.5, "success", prediction="POSITIVE", confidence=0.91)
    ev2 = tracker.record_event("absa", "v1.0.0", 40.0, "error", error_details="EngineUnavailableError")

    assert ev1["status"] == "success"
    assert ev2["status"] == "error"

    agg = tracker.get_aggregate_metrics()
    assert agg["total_requests"] == 2
    assert agg["successful_requests"] == 1
    assert agg["failed_requests"] == 1
    assert agg["error_rate"] == 0.5
    assert agg["avg_latency_ms"] == 12.5
    assert agg["p50_latency_ms"] == 12.5
    assert agg["p95_latency_ms"] == 12.5
    assert agg["engine_usage"]["sentiment"] == 1
    assert agg["engine_usage"]["absa"] == 1

    REQUEST_COUNT.labels(endpoint="/api/v1/predict", engine="sentiment", status="200").inc()
    PREDICTION_LATENCY.labels(engine="sentiment").observe(0.0125)
    ENGINE_AVAILABILITY.labels(engine="sentiment", model_version="v3.0.0", status="active").set(1)

    prom = export_prometheus_metrics().decode("utf-8")
    assert "sentiment_requests_total" in prom
    assert "sentiment_prediction_latency_seconds" in prom
    assert "sentiment_engine_available" in prom
    assert "sentiment_process_memory_mb" in prom
