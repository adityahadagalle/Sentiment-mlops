"""Four-engine pretrained inference manager with fault isolation, timeouts, and safe retries."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from src.core.config import Settings
from src.data.preprocessing import PreprocessingConfig, TextPreprocessor
from src.registry.model_registry import FourEngineRegistry

logger = logging.getLogger("sentiment_mlops.engines")

SENTIMENT_LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]


class EngineUnavailableError(RuntimeError):
    """Raised when a requested inference engine is unavailable or unloaded."""


class InferenceTimeoutError(TimeoutError):
    """Raised when inference exceeds configured timeout."""


class BaseEngine:
    """Base class for fault-isolated pretrained inference engines."""

    engine_key: str = "base"
    model_name: str = "unknown"
    model_version: str = "v1.0.0"
    architecture: str = "unknown"

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.status: str = "unavailable"
        self.error: Optional[str] = None
        self.checkpoint_path: Path = Path(".")

    @property
    def is_ready(self) -> bool:
        return self.status in ("active", "fallback")


class SentimentEngine(BaseEngine):
    """Engine 1: RoBERTa v3 Sentiment (with DistilBERT v2 fallback)."""

    engine_key = "sentiment"

    def __init__(self, primary_dir: Path, fallback_dir: Path, device: torch.device) -> None:
        super().__init__(device)
        self.preprocessor = TextPreprocessor(PreprocessingConfig())
        self.temperature = 1.0
        self.uncertainty_threshold = 0.60
        self.max_length = 192
        self.tokenizer: Any = None
        self.model: Any = None

        if primary_dir.exists():
            self._load(primary_dir, status="active", version="v3.0.0", name="roberta-base-amazon-sst5-v3")
        elif fallback_dir.exists():
            self._load(fallback_dir, status="fallback", version="v2.0.0", name="distilbert-base-uncased-amazon-sst5-v2")
        else:
            self.error = f"Neither {primary_dir} nor {fallback_dir} exists."

    def _load(self, ckpt_dir: Path, status: str, version: str, name: str) -> None:
        try:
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
            self.model_name = name
            self.model_version = version
            self.architecture = self.model.config.architectures[0] if getattr(self.model.config, "architectures", None) else "RobertaForSequenceClassification"
            self.max_length = 192 if "roberta" in name else 256
            self.status = status
        except Exception as exc:
            self.status = "unavailable"
            self.error = str(exc)

    @torch.no_grad()
    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        if not self.is_ready:
            raise EngineUnavailableError(f"Sentiment engine unavailable: {self.error}")
        cleaned = [self.preprocessor.clean_text(t) for t in texts]
        enc = self.tokenizer(cleaned, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits / self.temperature
        probs = F.softmax(logits, dim=-1).detach().cpu().tolist()
        results: List[Dict[str, Any]] = []
        for row in probs:
            idx = max(range(len(row)), key=lambda i: row[i])
            conf = round(float(row[idx]), 4)
            results.append({
                "sentiment": SENTIMENT_LABELS[idx],
                "confidence": conf,
                "is_uncertain": conf < self.uncertainty_threshold,
                "probabilities": {SENTIMENT_LABELS[i]: round(float(row[i]), 4) for i in range(len(SENTIMENT_LABELS))},
            })
        return results


class ABSAEngine(BaseEngine):
    """Engine 2: Two-Stage DeBERTa-v3 Aspect-Based Sentiment Analysis (ATE + ALSC)."""

    engine_key = "absa"
    model_name = "DeBERTa-v3-ABSA-Modular"
    model_version = "v1.0.0"
    architecture = "DebertaV2ForTokenClassification+DebertaV2ForSequenceClassification"

    def __init__(self, ate_dir: Path, alsc_dir: Path, device: torch.device) -> None:
        super().__init__(device)
        self.ate_dir = ate_dir
        self.alsc_dir = alsc_dir
        self.ate_tok: Any = None
        self.ate_model: Any = None
        self.alsc_tok: Any = None
        self.alsc_model: Any = None

        if ate_dir.exists() and alsc_dir.exists():
            try:
                meta_path = alsc_dir.parent / "absa_metadata.json"
                if (alsc_dir.parent / "alsc_v1_backup").exists():
                    # alsc/ is the upgraded v2.0.0 checkpoint; absa_metadata.json retains legacy v1.0.0 tag
                    self.model_version = "v2.0.0"
                elif meta_path.exists():
                    with open(meta_path, "r", encoding="utf-8") as f:
                        self.model_version = str(json.load(f).get("version", self.model_version))
                self.ate_tok = AutoTokenizer.from_pretrained(ate_dir)
                self.ate_model = AutoModelForTokenClassification.from_pretrained(ate_dir).to(device)
                self.ate_model.eval()
                self.alsc_tok = AutoTokenizer.from_pretrained(alsc_dir)
                self.alsc_model = AutoModelForSequenceClassification.from_pretrained(alsc_dir).to(device)
                self.alsc_model.eval()
                self.checkpoint_path = alsc_dir
                self.status = "active"
            except Exception as exc:
                self.status = "unavailable"
                self.error = str(exc)
        else:
            self.error = f"ABSA checkpoints missing at {ate_dir} or {alsc_dir}"

    def _extract_aspects(self, text: str) -> List[str]:
        enc = self.ate_tok(text, return_tensors="pt", truncation=True, max_length=192, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.ate_model(**enc).logits[0]
        preds = torch.argmax(logits, dim=-1).cpu().tolist()
        id2label = getattr(self.ate_model.config, "id2label", {0: "O", 1: "B-ASP", 2: "I-ASP"})

        aspects: List[str] = []
        cur_start: Optional[int] = None
        cur_end: Optional[int] = None
        for pred_id, (start, end) in zip(preds, offsets):
            if start == 0 and end == 0:
                continue
            tag = str(id2label.get(pred_id, id2label.get(str(pred_id), "O"))).upper()
            if "B" in tag:
                if cur_start is not None and cur_end is not None:
                    aspects.append(text[cur_start:cur_end].strip())
                cur_start, cur_end = start, end
            elif "I" in tag and cur_start is not None:
                cur_end = end
            else:
                if cur_start is not None and cur_end is not None:
                    aspects.append(text[cur_start:cur_end].strip())
                    cur_start, cur_end = None, None
        if cur_start is not None and cur_end is not None:
            aspects.append(text[cur_start:cur_end].strip())

        seen = set()
        unique: List[str] = []
        for asp in aspects:
            cleaned = re.sub(r"\s+", " ", asp).strip(".,!?:; ")
            if len(cleaned) >= 2 and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                unique.append(cleaned)
        return unique[:8]

    @torch.no_grad()
    def predict(self, text: str) -> Dict[str, Any]:
        if not self.is_ready:
            raise EngineUnavailableError(f"ABSA engine unavailable: {self.error}")
        aspects = self._extract_aspects(text)
        if not aspects:
            return {"aspects": [], "aspect_count": 0}

        pairs_a = [text] * len(aspects)
        enc = self.alsc_tok(pairs_a, aspects, truncation=True, max_length=192, padding=True, return_tensors="pt").to(self.device)
        logits = self.alsc_model(**enc).logits
        probs = F.softmax(logits, dim=-1).detach().cpu().tolist()
        id2label = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}

        items: List[Dict[str, Any]] = []
        for asp, row in zip(aspects, probs):
            idx = max(range(len(row)), key=lambda i: row[i])
            items.append({
                "aspect": asp,
                "sentiment": id2label[idx],
                "confidence": round(float(row[idx]), 4),
            })
        return {"aspects": items, "aspect_count": len(items)}


class EmotionEngine(BaseEngine):
    """Engine 3: RoBERTa-GoEmotions Multi-Label Emotion Detection."""

    engine_key = "emotion"
    model_name = "RoBERTa-GoEmotions-MultiLabel"
    model_version = "v1.0.0"
    architecture = "RobertaForSequenceClassification"

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        super().__init__(device)
        self.tokenizer: Any = None
        self.model: Any = None
        self.id2label: Dict[int, str] = {}

        if model_dir.exists():
            try:
                meta_path = model_dir / "emotion_metadata.json"
                if meta_path.exists():
                    with open(meta_path, "r", encoding="utf-8") as f:
                        self.model_version = str(json.load(f).get("version", self.model_version))
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
                self.model.eval()
                raw_map = getattr(self.model.config, "id2label", {})
                self.id2label = {int(k): str(v) for k, v in raw_map.items()}
                self.checkpoint_path = model_dir
                self.status = "active"
            except Exception as exc:
                self.status = "unavailable"
                self.error = str(exc)
        else:
            self.error = f"Emotion checkpoint missing at {model_dir}"

    @torch.no_grad()
    def predict(self, text: str, top_k: int = 3) -> Dict[str, Any]:
        if not self.is_ready:
            raise EngineUnavailableError(f"Emotion engine unavailable: {self.error}")
        enc = self.tokenizer(text, truncation=True, max_length=192, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits[0]
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        scored = [
            {"emotion": self.id2label.get(i, f"label_{i}"), "score": round(float(p), 4)}
            for i, p in enumerate(probs)
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        top = scored[:top_k]
        return {"top_emotions": top, "primary_emotion": top[0]["emotion"] if top else "neutral"}


class TopicEngine(BaseEngine):
    """Engine 4: all-MiniLM-L6-v2 Embeddings + HDBSCAN/KMeans Topic Discovery."""

    engine_key = "topic"
    model_name = "all-MiniLM-L6-v2-HDBSCAN"
    model_version = "v1.0.0"
    architecture = "BertModel+HDBSCAN"

    def __init__(self, model_dir: Path) -> None:
        # Topic embeddings run cleanly on CPU to preserve VRAM
        super().__init__(torch.device("cpu"))
        self.tokenizer: Any = None
        self.model: Any = None

        if model_dir.exists():
            try:
                meta_path = model_dir.parent / "topic_metadata.json"
                if meta_path.exists():
                    with open(meta_path, "r", encoding="utf-8") as f:
                        self.model_version = str(json.load(f).get("version", self.model_version))
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
                self.model = AutoModel.from_pretrained(model_dir).to(self.device)
                self.model.eval()
                self.checkpoint_path = model_dir
                self.status = "active"
            except Exception as exc:
                self.status = "unavailable"
                self.error = str(exc)
        else:
            self.error = f"Topic embedding checkpoint missing at {model_dir}"

    @torch.no_grad()
    def embed(self, texts: List[str]) -> np.ndarray:
        if not self.is_ready:
            raise EngineUnavailableError(f"Topic engine unavailable: {self.error}")
        enc = self.tokenizer(texts, truncation=True, max_length=256, padding=True, return_tensors="pt").to(self.device)
        out = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.size()).float()
        summed = torch.sum(out * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        emb = F.normalize(summed / counts, p=2, dim=1)
        return emb.detach().cpu().numpy()

    def discover_topics(self, texts: List[str]) -> Dict[str, Any]:
        if len(texts) < 2:
            raise ValueError("Topic discovery requires at least 2 texts.")
        embeddings = self.embed(texts)
        if len(texts) >= 15:
            clusterer = HDBSCAN(min_cluster_size=3, min_samples=2)
            labels = clusterer.fit_predict(embeddings)
        else:
            n_clusters = min(3, len(texts))
            labels = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42).fit_predict(embeddings)

        clusters: Dict[int, List[str]] = {}
        for txt, lbl in zip(texts, labels.tolist()):
            clusters.setdefault(int(lbl), []).append(txt)

        topics: List[Dict[str, Any]] = []
        for cid, docs in sorted(clusters.items()):
            keywords: List[str] = []
            try:
                vec = TfidfVectorizer(stop_words="english", max_features=5)
                vec.fit(docs)
                keywords = list(vec.get_feature_names_out())
            except Exception:
                keywords = []
            topics.append({
                "topic_id": cid,
                "label": "Outliers" if cid == -1 else f"Topic {cid}: {', '.join(keywords[:3])}",
                "document_count": len(docs),
                "keywords": keywords,
            })
        return {"topic_count": len(topics), "topics": topics}


class FourEngineManager:
    """Coordinates all four fault-isolated engines with timeouts, retries, and clean shutdown."""

    def __init__(self, settings: Settings, registry: FourEngineRegistry) -> None:
        self.settings = settings
        self.registry = registry
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mlops-infer")

        self.sentiment = SentimentEngine(
            settings.resolve_model_path(settings.sentiment_model_subdir),
            settings.resolve_model_path(settings.sentiment_fallback_subdir),
            self.device,
        )
        self.absa = ABSAEngine(
            settings.resolve_model_path(settings.absa_ate_subdir),
            settings.resolve_model_path(settings.absa_alsc_subdir),
            self.device,
        )
        self.emotion = EmotionEngine(
            settings.resolve_model_path(settings.emotion_model_subdir),
            self.device,
        )
        self.topic = TopicEngine(
            settings.resolve_model_path(settings.topic_model_subdir),
        )
        self._register_all()

    def _register_all(self) -> None:
        engines: List[tuple[BaseEngine, str, Optional[str]]] = [
            (self.sentiment, "sentiment_roberta_v3_amazon_sst", str(self.settings.resolve_model_path(self.settings.sentiment_fallback_subdir))),
            (self.absa, "absa_deberta_v3_ate_alsc", None),
            (self.emotion, "emotion_roberta_goemotions", None),
            (self.topic, "topics_all_minilm_l6_v2", None),
        ]
        for eng, ckpt_id, fb in engines:
            self.registry.register_engine(
                engine_key=eng.engine_key,
                model_name=eng.model_name,
                model_version=eng.model_version,
                architecture=eng.architecture,
                checkpoint_identifier=ckpt_id,
                artifact_location=eng.checkpoint_path,
                runtime_device=str(eng.device),
                status=eng.status,
                fallback_location=fb,
                extra_metadata={"error": eng.error} if eng.error else {},
            )

    def run_with_timeout_and_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute inference with timeout and controlled retry on transient TimeoutError only."""
        attempts = 1 + self.settings.max_safe_retries
        last_exc: Optional[Exception] = None
        for _ in range(attempts):
            future = self._executor.submit(fn, *args, **kwargs)
            try:
                return future.result(timeout=self.settings.inference_timeout_sec)
            except FuturesTimeoutError as exc:
                last_exc = exc
                logger.warning("Inference timed out after %.1fs", self.settings.inference_timeout_sec)
        raise InferenceTimeoutError(f"Inference timed out after {attempts} attempt(s): {last_exc}")

    def get_engine_status(self) -> Dict[str, Any]:
        return {
            "sentiment": {"status": self.sentiment.status, "model_version": self.sentiment.model_version, "device": str(self.sentiment.device)},
            "absa": {"status": self.absa.status, "model_version": self.absa.model_version, "device": str(self.absa.device)},
            "emotion": {"status": self.emotion.status, "model_version": self.emotion.model_version, "device": str(self.emotion.device)},
            "topic": {"status": self.topic.status, "model_version": self.topic.model_version, "device": str(self.topic.device)},
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
