"""API unit, integration, schema, validation, batch, error-handling, and health tests."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.inference.engines import EngineUnavailableError


class _StubEngine:
    def __init__(self, status: str = "active", version: str = "v3.0.0", ready: bool = True) -> None:
        self.status = status
        self.model_version = version
        self.is_ready = ready
        self.device = "cpu"


class _StubManager:
    def __init__(self) -> None:
        self.sentiment = _StubEngine("active", "v3.0.0", True)
        self.absa = _StubEngine("active", "v1.0.0", True)
        self.emotion = _StubEngine("active", "v1.0.0", True)
        self.topic = _StubEngine("active", "v1.0.0", True)

        self.sentiment.predict = self._sentiment_predict  # type: ignore[attr-defined]
        self.absa.predict = self._absa_predict  # type: ignore[attr-defined]
        self.emotion.predict = self._emotion_predict  # type: ignore[attr-defined]
        self.topic.discover_topics = self._topic_discover  # type: ignore[attr-defined]

    def _sentiment_predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        out = []
        for t in texts:
            low = t.lower()
            if "great" in low or "love" in low or "fantastic" in low:
                out.append({"sentiment": "POSITIVE", "confidence": 0.92, "is_uncertain": False, "probabilities": {"NEGATIVE": 0.02, "NEUTRAL": 0.06, "POSITIVE": 0.92}})
            elif "terrible" in low or "broken" in low:
                out.append({"sentiment": "NEGATIVE", "confidence": 0.90, "is_uncertain": False, "probabilities": {"NEGATIVE": 0.90, "NEUTRAL": 0.07, "POSITIVE": 0.03}})
            else:
                out.append({"sentiment": "NEUTRAL", "confidence": 0.65, "is_uncertain": False, "probabilities": {"NEGATIVE": 0.17, "NEUTRAL": 0.65, "POSITIVE": 0.18}})
        return out

    def _absa_predict(self, text: str) -> Dict[str, Any]:
        return {"aspects": [{"aspect": "battery", "sentiment": "POSITIVE", "confidence": 0.89}], "aspect_count": 1}

    def _emotion_predict(self, text: str) -> Dict[str, Any]:
        return {"top_emotions": [{"emotion": "joy", "score": 0.88}], "primary_emotion": "joy"}

    def _topic_discover(self, texts: List[str]) -> Dict[str, Any]:
        return {"topic_count": 2, "topics": [{"topic_id": 0, "label": "Topic 0", "document_count": len(texts), "keywords": ["product"]}]}

    def run_with_timeout_and_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    def get_engine_status(self) -> Dict[str, Any]:
        return {
            "sentiment": {"status": self.sentiment.status, "model_version": self.sentiment.model_version, "device": "cpu"},
            "absa": {"status": self.absa.status, "model_version": self.absa.model_version, "device": "cpu"},
            "emotion": {"status": self.emotion.status, "model_version": self.emotion.model_version, "device": "cpu"},
            "topic": {"status": self.topic.status, "model_version": self.topic.model_version, "device": "cpu"},
        }

    def shutdown(self) -> None:
        pass


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    stub = _StubManager()
    monkeypatch.setattr(api_main, "get_manager", lambda: stub)
    return TestClient(api_main.app)


def test_health_and_readiness(client: TestClient) -> None:
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "healthy"
    assert set(h.json()["engines"].keys()) == {"sentiment", "absa", "emotion", "topic"}

    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True
    assert r.json()["primary_sentiment_ready"] is True


def test_predict_schema_and_model_version(client: TestClient) -> None:
    resp = client.post("/api/v1/predict", json={"text": "Fantastic build quality!", "engine": "sentiment"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["engine_used"] == "sentiment"
    assert body["model_version"] == "v3.0.0"
    assert body["result"]["sentiment"] in ("POSITIVE", "NEUTRAL", "NEGATIVE")
    assert abs(sum(body["result"]["probabilities"].values()) - 1.0) < 0.01
    assert body["latency_ms"] >= 0
    assert len(body["request_id"]) > 10


def test_predict_all_engines(client: TestClient) -> None:
    for eng in ("sentiment", "absa", "emotion", "all"):
        resp = client.post("/api/v1/predict", json={"text": "Great battery life!", "engine": eng})
        assert resp.status_code == 200
        assert resp.json()["engine_used"] == eng


def test_input_validation_and_error_handling(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/api/v1/predict", json={"text": ""}).status_code == 422
    assert client.post("/api/v1/predict", json={"text": "   "}).status_code == 422
    assert client.post("/api/v1/predict", json={"text": "ok", "engine": "invalid"}).status_code == 422

    # Fault isolation: engine unavailable returns 503 without fabricating predictions
    mgr = api_main.get_manager()
    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise EngineUnavailableError("ABSA weights missing")
    monkeypatch.setattr(mgr, "run_with_timeout_and_retry", _fail)
    err = client.post("/api/v1/predict", json={"text": "Great screen", "engine": "absa"})
    assert err.status_code == 503


def test_batch_inference_and_mlops_endpoints(client: TestClient) -> None:
    batch = client.post(
        "/api/v1/predict/batch",
        json={"texts": ["Great quality!", "Terrible item, broken."], "engine": "sentiment"},
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2

    topics = client.post(
        "/api/v1/predict/batch",
        json={"texts": ["Battery is great", "Screen is bright", "Fast delivery"], "engine": "topic"},
    )
    assert topics.status_code == 200
    assert topics.json()["result"]["topic_count"] >= 1

    ov = client.get("/api/v1/mlops/overview")
    assert ov.status_code == 200
    assert "metrics" in ov.json()

    logs = client.get("/api/v1/mlops/logs?limit=5")
    assert logs.status_code == 200
    assert "logs" in logs.json()

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "sentiment_requests_total" in prom.text
