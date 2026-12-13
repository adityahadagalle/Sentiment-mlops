"""Reproducible 1,020-sample synthetic inference benchmark + MLflow metadata logging (NO TRAINING)."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.core.config import Settings
from src.inference.engines import FourEngineManager
from src.registry.model_registry import FourEngineRegistry
from src.tracking.mlflow_logger import log_inference_benchmark_to_mlflow

TEMPLATES = [
    ("POSITIVE", "The {product} works smoothly, build quality is {adj_pos}, and {aspect} exceeded expectations."),
    ("POSITIVE", "Absolutely love this {product}! Fast shipping and {adj_pos} {aspect}."),
    ("NEGATIVE", "Terrible {product}. The {aspect} failed after two days and customer support was {adj_neg}."),
    ("NEGATIVE", "Complete waste of money; {aspect} is {adj_neg} and stopped working."),
    ("NEUTRAL", "The {product} is average. The {aspect} works as expected, nothing extraordinary."),
    ("NEUTRAL", "Decent {product} for the price, though the {aspect} could be slightly better."),
]
PRODUCTS = ["laptop", "headset", "software suite", "coffee maker", "wireless mouse", "desk lamp", "speaker"]
ASPECTS = ["battery life", "screen", "installation", "audio clarity", "packaging", "durability", "user interface"]
ADJ_POS = ["outstanding", "reliable", "crisp", "sturdy", "impressive"]
ADJ_NEG = ["unresponsive", "flimsy", "disappointing", "defective", "sluggish"]


def generate_synthetic_dataset(output_path: Path, n_samples: int = 1020, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for i in range(n_samples):
        expected_tone, tmpl = TEMPLATES[i % len(TEMPLATES)]
        text = tmpl.format(
            product=rng.choice(PRODUCTS),
            aspect=rng.choice(ASPECTS),
            adj_pos=rng.choice(ADJ_POS),
            adj_neg=rng.choice(ADJ_NEG),
        )
        rows.append({
            "id": f"syn_{i:04d}",
            "text": text,
            "synthetic_intent": expected_tone,
            "data_origin": "SYNTHETIC_BENCHMARK_ONLY",
        })
    with open(output_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def run_benchmark(n_samples: int = 1020, batch_size: int = 32) -> Dict[str, Any]:
    settings = Settings()
    settings.validate_startup()
    registry = FourEngineRegistry(settings.artifacts_dir)
    manager = FourEngineManager(settings, registry)

    dataset_path = Path("data/benchmark_synthetic_1000.jsonl")
    rows = generate_synthetic_dataset(dataset_path, n_samples=n_samples)
    texts = [r["text"] for r in rows]

    batch_latencies_ms: List[float] = []
    per_sample_amortized_ms: List[float] = []
    predictions: List[Dict[str, Any]] = []

    # Warmup pass (excluded from steady-state batch percentiles)
    _ = manager.sentiment.predict(texts[: min(batch_size, len(texts))])

    t_start = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        t0 = time.perf_counter()
        preds = manager.sentiment.predict(batch)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        batch_latencies_ms.append(batch_ms)
        per_sample_amortized_ms.append(batch_ms / max(len(batch), 1))
        predictions.extend(preds)
    total_sec = time.perf_counter() - t_start

    # Sample verification on ABSA, Emotion, and Topic engines
    sample_text = "The battery life is fantastic, though the screen is slightly dim."
    absa_out = manager.absa.predict(sample_text) if manager.absa.is_ready else {"status": "unavailable"}
    emotion_out = manager.emotion.predict(sample_text) if manager.emotion.is_ready else {"status": "unavailable"}
    topic_out = manager.topic.discover_topics(texts[:30]) if manager.topic.is_ready else {"status": "unavailable"}

    lats = np.array(batch_latencies_ms, dtype=np.float64)
    sample_lats = np.array(per_sample_amortized_ms, dtype=np.float64)
    confs = [p["confidence"] for p in predictions]
    dist = dict(Counter(p["sentiment"] for p in predictions))
    uncertain_count = sum(1 for p in predictions if p["is_uncertain"])

    results = {
        "dataset_type": "SYNTHETIC_BENCHMARK_ONLY (not real-world customer data, never used for training)",
        "dataset_path": str(dataset_path).replace("\\", "/"),
        "total_samples": len(predictions),
        "batch_size": batch_size,
        "sentiment_model_version": manager.sentiment.model_version,
        "sentiment_model_name": manager.sentiment.model_name,
        "device": str(manager.sentiment.device),
        "total_elapsed_sec": round(total_sec, 3),
        "throughput_samples_per_sec": round(len(predictions) / max(total_sec, 1e-6), 2),
        "avg_ms_per_sample_end_to_end": round((total_sec * 1000.0) / max(len(predictions), 1), 3),
        "p50_ms_per_sample_amortized": round(float(np.percentile(sample_lats, 50)), 3),
        "p95_ms_per_sample_amortized": round(float(np.percentile(sample_lats, 95)), 3),
        "mean_batch_latency_ms": round(float(np.mean(lats)), 3),
        "p50_batch_latency_ms": round(float(np.percentile(lats, 50)), 3),
        "p95_batch_latency_ms": round(float(np.percentile(lats, 95)), 3),
        "mean_confidence": round(float(np.mean(confs)), 4),
        "uncertain_rate": round(uncertain_count / max(len(predictions), 1), 4),
        "predicted_distribution": dist,
        "other_engines_smoke": {
            "absa": absa_out,
            "emotion": emotion_out,
            "topic_count": topic_out.get("topic_count") if isinstance(topic_out, dict) else None,
        },
    }

    Path("reports").mkdir(parents=True, exist_ok=True)
    res_json = Path("reports/benchmark_results.json")
    with open(res_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    mlflow_run_id = log_inference_benchmark_to_mlflow(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name="sentimentai-inference-benchmarks",
        run_name=f"benchmark_{manager.sentiment.model_version}_{n_samples}",
        params={
            "dataset_type": "SYNTHETIC_BENCHMARK_ONLY",
            "n_samples": n_samples,
            "batch_size": batch_size,
            "sentiment_model_version": manager.sentiment.model_version,
            "device": str(manager.sentiment.device),
        },
        metrics={
            "total_elapsed_sec": results["total_elapsed_sec"],
            "throughput_samples_per_sec": results["throughput_samples_per_sec"],
            "avg_ms_per_sample_end_to_end": results["avg_ms_per_sample_end_to_end"],
            "p50_ms_per_sample_amortized": results["p50_ms_per_sample_amortized"],
            "p95_ms_per_sample_amortized": results["p95_ms_per_sample_amortized"],
            "mean_batch_latency_ms": results["mean_batch_latency_ms"],
            "p50_batch_latency_ms": results["p50_batch_latency_ms"],
            "p95_batch_latency_ms": results["p95_batch_latency_ms"],
            "mean_confidence": results["mean_confidence"],
            "uncertain_rate": results["uncertain_rate"],
        },
        artifacts=[res_json, registry.manifest_path],
    )
    results["mlflow_run_id"] = mlflow_run_id
    with open(res_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    md_lines = [
        "# Inference Benchmark Report (Synthetic Evaluation Dataset)",
        "",
        "> **Dataset Notice:** Generated from fixed synthetic review templates (`SYNTHETIC_BENCHMARK_ONLY`). Clearly distinguished from real-world customer data and never used for model training.",
        "",
        f"- **Total Samples:** {results['total_samples']} (`batch_size={batch_size}`)",
        f"- **Primary Sentiment Model:** `{results['sentiment_model_name']}` (`{results['sentiment_model_version']}`)",
        f"- **Runtime Device:** `{results['device']}`",
        f"- **MLflow Run ID:** `{mlflow_run_id}`",
        f"- **End-to-End Throughput:** `{results['throughput_samples_per_sec']} samples/sec` (`{results['total_elapsed_sec']} s` total)",
        f"- **Per-Sample Latency:** End-to-End Avg `{results['avg_ms_per_sample_end_to_end']} ms` | Amortized P50 `{results['p50_ms_per_sample_amortized']} ms` | Amortized P95 `{results['p95_ms_per_sample_amortized']} ms`",
        f"- **Per-Batch Latency (N={batch_size}):** Mean `{results['mean_batch_latency_ms']} ms` | P50 `{results['p50_batch_latency_ms']} ms` | P95 `{results['p95_batch_latency_ms']} ms`",
        f"- **Mean Confidence:** `{results['mean_confidence']}` (Uncertain rate: `{results['uncertain_rate']}`)",
        f"- **Predicted Distribution:** `{results['predicted_distribution']}`",
        "",
    ]
    with open("reports/BENCHMARK_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    manager.shutdown()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1,020-sample synthetic inference benchmark.")
    parser.add_argument("--samples", type=int, default=1020)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    res = run_benchmark(n_samples=args.samples, batch_size=args.batch_size)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
