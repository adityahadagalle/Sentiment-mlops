"""Single reproducible CLI entrypoint for the end-to-end SentimentAI MLOps pipeline."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("sentiment_mlops.pipeline")


def _run_module(module: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, "-m", module] + (extra_args or [])
    logger.info("Executing: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_docker_build(tag: str = "sentiment-mlops-api:latest") -> None:
    cmd = ["docker", "build", "-t", tag, "."]
    logger.info("Executing: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="SentimentAI MLOps End-to-End Pipeline CLI")
    parser.add_argument(
        "stage",
        choices=["prepare-data", "train", "evaluate", "build-docker", "run-all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_config.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/training_config.yaml"))
    parser.add_argument("--docker-tag", type=str, default="sentiment-mlops-api:latest")
    args = parser.parse_args()

    if args.stage in ("prepare-data", "run-all"):
        _run_module("src.data.pipeline", ["--config", str(args.data_config)])

    if args.stage in ("train", "run-all"):
        _run_module(
            "src.training.run_experiments",
            ["--config", str(args.train_config), "--data-config", str(args.data_config)],
        )

    if args.stage in ("evaluate", "run-all"):
        _run_module("src.evaluation.evaluator")

    if args.stage in ("build-docker", "run-all"):
        run_docker_build(args.docker_tag)


if __name__ == "__main__":
    main()
