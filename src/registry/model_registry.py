"""Lightweight 4-engine model manifest and artifact registry (no training)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_checkpoint_checksum(checkpoint_dir: Path) -> str:
    """Compute SHA-256 checksum of primary model weights file if present."""
    if not checkpoint_dir.exists():
        return "unavailable"
    for candidate in ("model.safetensors", "pytorch_model.bin"):
        target = checkpoint_dir / candidate
        if target.exists():
            h = hashlib.sha256()
            with open(target, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest()
    return "no-weights-file"


class FourEngineRegistry:
    """Tracks all four SentimentAI pretrained inference engines in artifacts/model_manifest.json."""

    CONFIG_VERSION = "1.0.0"

    def __init__(self, artifacts_dir: Path = Path("artifacts")) -> None:
        self.artifacts_dir = artifacts_dir
        self.manifest_path = self.artifacts_dir / "model_manifest.json"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[str, Dict[str, Any]] = {}
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._entries = data.get("engines", {})
            except Exception:
                self._entries = {}

    def register_engine(
        self,
        engine_key: str,
        model_name: str,
        model_version: str,
        architecture: str,
        checkpoint_identifier: str,
        artifact_location: Path,
        runtime_device: str,
        status: str,
        fallback_location: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        checksum = compute_checkpoint_checksum(artifact_location)
        entry = {
            "engine_key": engine_key,
            "model_name": model_name,
            "model_version": model_version,
            "architecture": architecture,
            "checkpoint_identifier": checkpoint_identifier,
            "artifact_location": str(artifact_location).replace("\\", "/"),
            "fallback_location": fallback_location,
            "artifact_checksum": checksum,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
            "config_version": self.CONFIG_VERSION,
            "runtime_device": runtime_device,
            "status": status,
            "metadata": extra_metadata or {},
        }
        self._entries[engine_key] = entry
        self.save()
        return entry

    def save(self) -> None:
        payload = {
            "config_version": self.CONFIG_VERSION,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "engines": self._entries,
        }
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def get_all_engines(self) -> List[Dict[str, Any]]:
        return list(self._entries.values())

    def get_engine(self, engine_key: str) -> Optional[Dict[str, Any]]:
        return self._entries.get(engine_key)
