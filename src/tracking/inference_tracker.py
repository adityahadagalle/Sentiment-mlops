"""Structured per-request inference tracking, resource telemetry, and aggregate metrics."""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import psutil


class InferenceTracker:
    """Thread-safe inference request logger and aggregator."""

    def __init__(self, log_path: Path = Path("logs/inference_events.jsonl"), max_memory_logs: int = 500) -> None:
        self._lock = threading.Lock()
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._recent_logs: Deque[Dict[str, Any]] = deque(maxlen=max_memory_logs)
        self._latencies_ms: Deque[float] = deque(maxlen=5000)
        self._engine_latencies: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=2000))
        self._engine_counts: Counter[str] = Counter()
        self._engine_errors: Counter[str] = Counter()
        self._model_counts: Counter[str] = Counter()
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0
        self._process = psutil.Process()

    def _resource_snapshot(self) -> Dict[str, float]:
        try:
            mem_mb = round(self._process.memory_info().rss / (1024 * 1024), 2)
            cpu_pct = round(psutil.cpu_percent(interval=None), 2)
            return {"cpu_percent": cpu_pct, "memory_mb": mem_mb}
        except Exception:
            return {"cpu_percent": 0.0, "memory_mb": 0.0}

    def record_event(
        self,
        engine_used: str,
        model_version: str,
        latency_ms: float,
        status: str,
        input_source: str = "api",
        prediction: Any = None,
        confidence: Optional[float] = None,
        error_details: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        req_id = request_id or str(uuid.uuid4())
        res = self._resource_snapshot()
        event = {
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input_source": input_source,
            "engine_used": engine_used,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3),
            "status": status,
            "error_details": error_details,
            "cpu_percent": res["cpu_percent"],
            "memory_mb": res["memory_mb"],
        }

        with self._lock:
            self.total_requests += 1
            self._engine_counts[engine_used] += 1
            self._model_counts[f"{engine_used}:{model_version}"] += 1
            if status == "success":
                self.successful_requests += 1
                self._latencies_ms.append(event["latency_ms"])
                self._engine_latencies[engine_used].append(event["latency_ms"])
            else:
                self.failed_requests += 1
                self._engine_errors[engine_used] += 1

            self._recent_logs.appendleft(event)
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
            except Exception:
                pass

        return event

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._recent_logs)[:limit]

    def get_aggregate_metrics(self) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies_ms)
            n = len(lats)
            avg_lat = round(sum(lats) / n, 3) if n else 0.0
            p50_lat = round(lats[min(n - 1, int(0.50 * n))], 3) if n else 0.0
            p95_lat = round(lats[min(n - 1, int(0.95 * n))], 3) if n else 0.0
            error_rate = round(self.failed_requests / max(self.total_requests, 1), 4)

            engine_perf: Dict[str, Any] = {}
            for eng, count in self._engine_counts.items():
                elats = sorted(self._engine_latencies[eng])
                en = len(elats)
                engine_perf[eng] = {
                    "requests": count,
                    "errors": self._engine_errors[eng],
                    "avg_latency_ms": round(sum(elats) / en, 3) if en else 0.0,
                    "p95_latency_ms": round(elats[min(en - 1, int(0.95 * en))], 3) if en else 0.0,
                }

            return {
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "error_rate": error_rate,
                "avg_latency_ms": avg_lat,
                "p50_latency_ms": p50_lat,
                "p95_latency_ms": p95_lat,
                "engine_usage": dict(self._engine_counts),
                "model_usage": dict(self._model_counts),
                "model_performance": engine_perf,
                "resource_usage": self._resource_snapshot(),
            }
