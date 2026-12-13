"""Singleton-ready RoBERTa sentiment predictor with validation-fitted temperature scaling."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.preprocessing import PreprocessingConfig, TextPreprocessor
from src.registry.model_registry import ModelRegistry

LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


class SentimentPredictor:
    """Loads a versioned RoBERTa checkpoint once and serves calibrated predictions."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        artifacts_dir: Path = Path("artifacts"),
        max_length: int = 192,
    ) -> None:
        self.artifacts_dir = artifacts_dir
        self.max_length = max_length
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.preprocessor = TextPreprocessor(PreprocessingConfig())
        self.tokenizer: Any = None
        self.model: Any = None
        self.temperature: float = 1.0
        self.uncertainty_threshold: float = 0.60
        self.model_version: str = "unloaded"
        self.architecture: str = "roberta-base"
        self.checkpoint_path: Optional[Path] = None
        self.is_loaded: bool = False

        resolved_dir = self._resolve_checkpoint_dir(model_dir)
        if resolved_dir is not None and resolved_dir.exists():
            self._load_checkpoint(resolved_dir)

    def _resolve_checkpoint_dir(self, explicit_dir: Optional[Path]) -> Optional[Path]:
        if explicit_dir is not None:
            self.model_version = os.getenv("SENTIMENT_MODEL_VERSION", explicit_dir.name)
            return explicit_dir

        env_dir = os.getenv("SENTIMENT_MODEL_DIR")
        if env_dir:
            p = Path(env_dir)
            self.model_version = os.getenv("SENTIMENT_MODEL_VERSION", p.name)
            return p

        if (self.artifacts_dir / "registry.json").exists():
            registry = ModelRegistry(self.artifacts_dir)
            active = registry.get_active_production()
            if active:
                self.model_version = active["model_version"]
                self.architecture = active.get("architecture", "roberta-base")
                self.max_length = int(active.get("hyperparameters", {}).get("max_length", self.max_length))
                return Path(active["checkpoint_path"])
        return None

    def _load_checkpoint(self, ckpt_dir: Path) -> None:
        cal_path = ckpt_dir / "calibration_config.json"
        if cal_path.exists():
            with open(cal_path, "r", encoding="utf-8") as f:
                cal = json.load(f)
            self.temperature = float(cal.get("temperature", 1.0))
            self.uncertainty_threshold = float(cal.get("uncertainty_threshold", 0.60))

        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(self.device)
        self.model.eval()
        self.checkpoint_path = ckpt_dir
        self.is_loaded = True

    def _validate_and_clean(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")
        cleaned = self.preprocessor.clean_text(text)
        if not cleaned:
            raise ValueError("Input text is empty after cleaning.")
        return cleaned

    @torch.no_grad()
    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Sentiment model is not loaded.")
        if not texts:
            raise ValueError("Batch texts list must not be empty.")

        cleaned_texts = [self._validate_and_clean(t) for t in texts]
        t0 = time.perf_counter()
        enc = self.tokenizer(
            cleaned_texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**enc).logits
        scaled_logits = logits / self.temperature
        probs = F.softmax(scaled_logits, dim=-1).detach().cpu().tolist()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        predictions: List[Dict[str, Any]] = []
        for prob_row in probs:
            best_idx = max(range(len(prob_row)), key=lambda i: prob_row[i])
            conf = round(float(prob_row[best_idx]), 4)
            predictions.append({
                "sentiment": LABELS[best_idx],
                "confidence": conf,
                "is_uncertain": conf < self.uncertainty_threshold,
                "probabilities": {LABELS[i]: round(float(prob_row[i]), 4) for i in range(len(LABELS))},
                "model_version": self.model_version,
            })

        return {
            "predictions": predictions,
            "model_version": self.model_version,
            "latency_ms": total_latency_ms,
        }

    def predict(self, text: str) -> Dict[str, Any]:
        res = self.predict_batch([text])
        pred = res["predictions"][0]
        pred["latency_ms"] = res["latency_ms"]
        return pred
