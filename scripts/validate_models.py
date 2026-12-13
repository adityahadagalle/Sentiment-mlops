"""Validate MODEL_BASE_DIR and all four pretrained model checkpoints before running API or Docker."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def _load_env_model_base_dir() -> Path:
    env_val = os.getenv("MODEL_BASE_DIR")
    if env_val:
        return Path(env_val)
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and line.startswith("MODEL_BASE_DIR="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return Path(val)
    return Path("./models")


REQUIRED_ENGINES: Dict[str, List[str]] = {
    "sentiment_primary (RoBERTa v3)": [
        "sentiment_roberta_v3_amazon_sst/config.json",
        "sentiment_roberta_v3_amazon_sst/model.safetensors",
    ],
    "absa (DeBERTa-v3 ATE + ALSC)": [
        "absa/ate/config.json",
        "absa/alsc/config.json",
        "absa/alsc/model.safetensors",
    ],
    "emotion (RoBERTa-GoEmotions)": [
        "emotion/config.json",
        "emotion/model.safetensors",
    ],
    "topic (all-MiniLM-L6-v2)": [
        "topics/embedding_model/config.json",
        "topics/embedding_model/model.safetensors",
    ],
}

OPTIONAL_FALLBACK: Dict[str, List[str]] = {
    "sentiment_fallback (DistilBERT v2)": [
        "sentiment_distilbert_v2_amazon_sst/config.json",
        "sentiment_distilbert_v2_amazon_sst/model.safetensors",
    ]
}


def validate_models(base_dir: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not base_dir.exists() or not base_dir.is_dir():
        errors.append(
            f"MODEL_BASE_DIR does not exist: '{base_dir.resolve()}'. "
            "Set MODEL_BASE_DIR in .env or run scripts/setup_models.ps1."
        )
        return False, errors

    print(f"Validating pretrained checkpoints in: {base_dir.resolve()}")
    for engine_name, rel_files in REQUIRED_ENGINES.items():
        missing = [rf for rf in rel_files if not (base_dir / rf).exists()]
        if missing:
            print(f"  [MISSING] {engine_name}: {', '.join(missing)}")
            errors.append(f"{engine_name} missing: {', '.join(missing)}")
        else:
            print(f"  [OK]      {engine_name}")

    for fb_name, rel_files in OPTIONAL_FALLBACK.items():
        missing = [rf for rf in rel_files if not (base_dir / rf).exists()]
        status = "OK" if not missing else "ABSENT (optional fallback)"
        print(f"  [{status}] {fb_name}")

    return len(errors) == 0, errors


def main() -> int:
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else _load_env_model_base_dir()
    ok, errors = validate_models(base_dir)
    if not ok:
        print("\nERROR: Pretrained model validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        print(
            "\nHow to fix:\n"
            "  1. Obtain the pretrained checkpoints from the source repository (college_mini_project/models)\n"
            "     or your artifact store, and place them under ./models/ OR\n"
            "  2. Set MODEL_BASE_DIR in .env to point to your local models directory.\n"
            "  3. Re-run: python scripts/validate_models.py",
            file=sys.stderr,
        )
        return 1
    print("\nAll four required pretrained model checkpoints are present and valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
