"""Centralized configuration and startup validation for SentimentAI MLOps."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "SentimentAI-MLOps"
    app_env: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    model_base_dir: Path = Path("../sentiment-intelligence-platform-main/models")
    sentiment_model_subdir: str = "sentiment_roberta_v3_amazon_sst"
    sentiment_fallback_subdir: str = "sentiment_distilbert_v2_amazon_sst"
    absa_ate_subdir: str = "absa/ate"
    absa_alsc_subdir: str = "absa/alsc"
    emotion_model_subdir: str = "emotion"
    topic_model_subdir: str = "topics/embedding_model"

    artifacts_dir: Path = Path("artifacts")
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"
    inference_log_path: Path = Path("logs/inference_events.jsonl")

    inference_timeout_sec: float = Field(default=15.0, gt=0.5, le=120.0)
    max_safe_retries: int = Field(default=1, ge=0, le=3)
    max_batch_size: int = Field(default=64, ge=1, le=256)
    max_text_length: int = Field(default=10000, ge=50, le=50000)
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:8000"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {allowed}, got {v}")
        return upper

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def resolve_model_path(self, subdir: str) -> Path:
        return self.model_base_dir / subdir

    def validate_startup(self) -> dict:
        """Validate required directories and report which model checkpoints are accessible."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.inference_log_path.parent.mkdir(parents=True, exist_ok=True)
        os.makedirs("reports", exist_ok=True)

        paths = {
            "sentiment_primary": self.resolve_model_path(self.sentiment_model_subdir),
            "sentiment_fallback": self.resolve_model_path(self.sentiment_fallback_subdir),
            "absa_ate": self.resolve_model_path(self.absa_ate_subdir),
            "absa_alsc": self.resolve_model_path(self.absa_alsc_subdir),
            "emotion": self.resolve_model_path(self.emotion_model_subdir),
            "topic": self.resolve_model_path(self.topic_model_subdir),
        }
        return {name: p.exists() for name, p in paths.items()}
