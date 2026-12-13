"""Data drift and prediction drift analysis (alert-only, never auto-retrains)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and incoming arrays."""
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, 1.0)
    return round(float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))), 4)


def compute_js_divergence(ref_dist: Dict[str, int], cur_dist: Dict[str, int], labels: List[str]) -> float:
    """Compute Jensen-Shannon divergence between two discrete class distributions."""
    ref_total = max(sum(ref_dist.values()), 1)
    cur_total = max(sum(cur_dist.values()), 1)
    p = np.array([max(ref_dist.get(lbl, 0) / ref_total, 1e-9) for lbl in labels], dtype=np.float64)
    q = np.array([max(cur_dist.get(lbl, 0) / cur_total, 1e-9) for lbl in labels], dtype=np.float64)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return round(0.5 * (kl_pm + kl_qm), 4)


def analyze_drift(
    reference_jsonl: Path,
    incoming_records: List[Dict[str, Any]],
    psi_threshold: float = 0.20,
    js_threshold: float = 0.10,
) -> Dict[str, Any]:
    """Compare incoming inference records against reference dataset (alert-only)."""
    with open(reference_jsonl, "r", encoding="utf-8") as f:
        ref_rows = [json.loads(line) for line in f if line.strip()]

    ref_lengths = np.array([len(r["text"].split()) for r in ref_rows], dtype=np.float64)
    cur_lengths = np.array([len(r["text"].split()) for r in incoming_records], dtype=np.float64)

    ref_classes = Counter(r["label_name"] for r in ref_rows)
    cur_classes = Counter(r["predicted_sentiment"] for r in incoming_records)

    length_psi = compute_psi(ref_lengths, cur_lengths, bins=10)
    class_js = compute_js_divergence(dict(ref_classes), dict(cur_classes), ["NEGATIVE", "NEUTRAL", "POSITIVE"])

    drift_detected = (length_psi >= psi_threshold) or (class_js >= js_threshold)
    return {
        "reference_count": len(ref_rows),
        "incoming_count": len(incoming_records),
        "text_length_psi": length_psi,
        "prediction_class_js_divergence": class_js,
        "psi_threshold": psi_threshold,
        "js_threshold": js_threshold,
        "drift_detected": drift_detected,
        "action": "ALERT_ONLY_NO_AUTO_RETRAIN" if drift_detected else "OK",
        "reference_class_dist": dict(ref_classes),
        "incoming_class_dist": dict(cur_classes),
    }
