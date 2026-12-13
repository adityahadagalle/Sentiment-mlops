"""MLflow integration strictly for inference experiments, benchmark metrics, and manifest artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import mlflow


def log_inference_benchmark_to_mlflow(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifacts: list[Path],
) -> str:
    """Log an inference benchmark or evaluation run to MLflow (never model training)."""
    Path("artifacts").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for art in artifacts:
            if art.exists():
                mlflow.log_artifact(str(art))
        return run.info.run_id
