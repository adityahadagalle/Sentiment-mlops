"""Pydantic schemas for the 4-engine SentimentAI MLOps FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Input text to analyze")
    engine: Literal["sentiment", "absa", "emotion", "all"] = Field(
        default="sentiment", description="Inference engine to invoke"
    )
    input_source: str = Field(default="api", max_length=64, description="Caller or batch source identifier")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=64, description="Batch of input texts")
    engine: Literal["sentiment", "topic"] = Field(default="sentiment", description="Batch engine")
    input_source: str = Field(default="batch_api", max_length=64)


class PredictResponse(BaseModel):
    request_id: str
    engine_used: str
    model_version: str
    result: Dict[str, Any]
    latency_ms: float


class BatchPredictResponse(BaseModel):
    request_id: str
    engine_used: str
    model_version: str
    count: int
    result: Any
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    engines: Dict[str, Any]


class ReadinessResponse(BaseModel):
    ready: bool
    primary_sentiment_ready: bool
    engines: Dict[str, Any]
    startup_paths: Optional[Dict[str, bool]] = None
