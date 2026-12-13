"""Standalone FastAPI inference and MLOps telemetry service for SentimentAI."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ReadinessResponse,
)
from src.core.config import Settings
from src.core.logging_config import setup_logging
from src.inference.engines import (
    EngineUnavailableError,
    FourEngineManager,
    InferenceTimeoutError,
)
from src.monitoring.metrics import (
    ENGINE_AVAILABILITY,
    ERROR_COUNT,
    PREDICTION_LATENCY,
    REQUEST_COUNT,
    export_prometheus_metrics,
)
from src.registry.model_registry import FourEngineRegistry
from src.tracking.inference_tracker import InferenceTracker

settings = Settings()
logger = setup_logging(settings.log_level)

_registry: FourEngineRegistry | None = None
_manager: FourEngineManager | None = None
_tracker: InferenceTracker | None = None
_startup_paths: dict[str, bool] = {}


def get_registry() -> FourEngineRegistry:
    global _registry
    if _registry is None:
        _registry = FourEngineRegistry(settings.artifacts_dir)
    return _registry


def get_manager() -> FourEngineManager:
    global _manager
    if _manager is None:
        _manager = FourEngineManager(settings, get_registry())
    return _manager


def get_tracker() -> InferenceTracker:
    global _tracker
    if _tracker is None:
        _tracker = InferenceTracker(settings.inference_log_path)
    return _tracker


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    global _startup_paths
    _startup_paths = settings.validate_startup()
    mgr = get_manager()
    get_tracker()
    for eng_key, info in mgr.get_engine_status().items():
        ENGINE_AVAILABILITY.labels(
            engine=eng_key,
            model_version=info["model_version"],
            status=info["status"],
        ).set(1 if info["status"] in ("active", "fallback") else 0)
    logger.info("SentimentAI MLOps service started", extra={"engines": mgr.get_engine_status()})
    yield
    if _manager is not None:
        _manager.shutdown()
    logger.info("SentimentAI MLOps service shut down cleanly")


app = FastAPI(
    title="SentimentAI Enterprise — MLOps Platform",
    version="1.0.0",
    description="4-Engine Pretrained NLP Inference Service with Registry, Inference Tracking, and Prometheus Metrics.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    mgr = get_manager()
    statuses = mgr.get_engine_status()
    any_ready = any(v["status"] in ("active", "fallback") for v in statuses.values())
    return HealthResponse(
        status="healthy" if any_ready else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        engines=statuses,
    )


@app.get("/ready", response_model=ReadinessResponse)
def readiness() -> ReadinessResponse:
    mgr = get_manager()
    statuses = mgr.get_engine_status()
    primary_ready = statuses["sentiment"]["status"] in ("active", "fallback")
    if not primary_ready:
        raise HTTPException(status_code=503, detail="Primary sentiment engine is not ready.")
    return ReadinessResponse(
        ready=True,
        primary_sentiment_ready=primary_ready,
        engines=statuses,
        startup_paths=_startup_paths,
    )


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    text = req.text.strip()
    if not text:
        REQUEST_COUNT.labels(endpoint="/api/v1/predict", engine=req.engine, status="422").inc()
        ERROR_COUNT.labels(engine=req.engine, error_type="validation_error").inc()
        raise HTTPException(status_code=422, detail="Input text must not be empty or whitespace.")

    mgr = get_manager()
    tracker = get_tracker()
    req_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        if req.engine == "sentiment":
            res = mgr.run_with_timeout_and_retry(mgr.sentiment.predict, [text])[0]
            ver = mgr.sentiment.model_version
            pred_summary, conf = res["sentiment"], res["confidence"]
        elif req.engine == "absa":
            res = mgr.run_with_timeout_and_retry(mgr.absa.predict, text)
            ver = mgr.absa.model_version
            pred_summary, conf = f"{res['aspect_count']} aspects", None
        elif req.engine == "emotion":
            res = mgr.run_with_timeout_and_retry(mgr.emotion.predict, text)
            ver = mgr.emotion.model_version
            pred_summary = res["primary_emotion"]
            conf = res["top_emotions"][0]["score"] if res["top_emotions"] else None
        else:  # all
            sent = mgr.run_with_timeout_and_retry(mgr.sentiment.predict, [text])[0]
            absa = mgr.run_with_timeout_and_retry(mgr.absa.predict, text) if mgr.absa.is_ready else {"error": "unavailable"}
            emo = mgr.run_with_timeout_and_retry(mgr.emotion.predict, text) if mgr.emotion.is_ready else {"error": "unavailable"}
            res = {"sentiment": sent, "absa": absa, "emotion": emo}
            ver = mgr.sentiment.model_version
            pred_summary, conf = sent["sentiment"], sent["confidence"]
    except EngineUnavailableError as exc:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        REQUEST_COUNT.labels(endpoint="/api/v1/predict", engine=req.engine, status="503").inc()
        ERROR_COUNT.labels(engine=req.engine, error_type="engine_unavailable").inc()
        tracker.record_event(req.engine, "unavailable", lat_ms, "error", req.input_source, error_details=str(exc), request_id=req_id)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InferenceTimeoutError as exc:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        REQUEST_COUNT.labels(endpoint="/api/v1/predict", engine=req.engine, status="504").inc()
        ERROR_COUNT.labels(engine=req.engine, error_type="timeout").inc()
        tracker.record_event(req.engine, "timeout", lat_ms, "error", req.input_source, error_details=str(exc), request_id=req_id)
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except Exception as exc:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        REQUEST_COUNT.labels(endpoint="/api/v1/predict", engine=req.engine, status="500").inc()
        ERROR_COUNT.labels(engine=req.engine, error_type="internal_error").inc()
        tracker.record_event(req.engine, "unknown", lat_ms, "error", req.input_source, error_details=type(exc).__name__, request_id=req_id)
        raise HTTPException(status_code=500, detail="Inference execution failed.") from exc

    lat_sec = time.perf_counter() - t0
    lat_ms = round(lat_sec * 1000.0, 3)
    REQUEST_COUNT.labels(endpoint="/api/v1/predict", engine=req.engine, status="200").inc()
    PREDICTION_LATENCY.labels(engine=req.engine).observe(lat_sec)
    tracker.record_event(
        engine_used=req.engine,
        model_version=ver,
        latency_ms=lat_ms,
        status="success",
        input_source=req.input_source,
        prediction=pred_summary,
        confidence=conf,
        request_id=req_id,
    )
    return PredictResponse(request_id=req_id, engine_used=req.engine, model_version=ver, result=res, latency_ms=lat_ms)


@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    cleaned = [t.strip() for t in req.texts if t and t.strip()]
    if len(cleaned) != len(req.texts):
        raise HTTPException(status_code=422, detail="All batch items must be non-empty strings.")

    mgr = get_manager()
    tracker = get_tracker()
    req_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        if req.engine == "sentiment":
            res = mgr.run_with_timeout_and_retry(mgr.sentiment.predict, cleaned)
            ver = mgr.sentiment.model_version
        else:
            res = mgr.run_with_timeout_and_retry(mgr.topic.discover_topics, cleaned)
            ver = mgr.topic.model_version
    except EngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InferenceTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc

    lat_sec = time.perf_counter() - t0
    lat_ms = round(lat_sec * 1000.0, 3)
    REQUEST_COUNT.labels(endpoint="/api/v1/predict/batch", engine=req.engine, status="200").inc()
    PREDICTION_LATENCY.labels(engine=req.engine).observe(lat_sec)
    tracker.record_event(
        engine_used=req.engine,
        model_version=ver,
        latency_ms=lat_ms,
        status="success",
        input_source=req.input_source,
        prediction=f"batch({len(cleaned)})",
        request_id=req_id,
    )
    return BatchPredictResponse(
        request_id=req_id,
        engine_used=req.engine,
        model_version=ver,
        count=len(cleaned),
        result=res,
        latency_ms=lat_ms,
    )


@app.get("/api/v1/mlops/overview")
def mlops_overview() -> dict:
    registry = get_registry()
    tracker = get_tracker()
    mgr = get_manager()
    return {
        "engines": registry.get_all_engines(),
        "live_status": mgr.get_engine_status(),
        "metrics": tracker.get_aggregate_metrics(),
    }


@app.get("/api/v1/mlops/logs")
def mlops_logs(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    tracker = get_tracker()
    return {"logs": tracker.get_recent_logs(limit=limit)}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=export_prometheus_metrics(), media_type="text/plain; version=0.0.4")
