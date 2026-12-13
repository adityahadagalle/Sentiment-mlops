"""Model-loading, 4-engine registry, and real checkpoint integration tests (no training)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import Settings
from src.inference.engines import FourEngineManager
from src.registry.model_registry import FourEngineRegistry


def test_startup_config_validation() -> None:
    s = Settings()
    status = s.validate_startup()
    assert isinstance(status, dict)
    assert "sentiment_primary" in status


@pytest.mark.skipif(
    not Path("../sentiment-intelligence-platform-main/models/sentiment_roberta_v3_amazon_sst").exists(),
    reason="Pretrained model directory not present locally (e.g. CI runner)",
)
def test_four_engine_loading_and_constraints() -> None:
    settings = Settings()
    registry = FourEngineRegistry(settings.artifacts_dir)
    mgr = FourEngineManager(settings, registry)
    try:
        assert mgr.sentiment.is_ready is True
        assert mgr.sentiment.model_version == "v3.0.0"
        assert mgr.absa.is_ready is True
        assert mgr.emotion.is_ready is True
        assert mgr.topic.is_ready is True

        # Representative constraints (not brittle hardcoded single-label assertions)
        pos = mgr.sentiment.predict(["Fantastic product, works smoothly and exceeded expectations!"])[0]
        assert pos["sentiment"] in ("POSITIVE", "NEUTRAL")
        assert 0.0 <= pos["confidence"] <= 1.0

        neg = mgr.sentiment.predict(["Complete waste of money. Broken on arrival and useless."])[0]
        assert neg["sentiment"] in ("NEGATIVE", "NEUTRAL")

        absa_res = mgr.absa.predict("The battery life is great, though the screen is dim.")
        assert absa_res["aspect_count"] >= 1

        emo_res = mgr.emotion.predict("I am thrilled and grateful for this upgrade!")
        assert len(emo_res["top_emotions"]) >= 1

        manifest = registry.get_all_engines()
        assert len(manifest) == 4
        assert all(len(e["artifact_checksum"]) == 64 for e in manifest)
    finally:
        mgr.shutdown()
