"""Dataset schema validation, fingerprinting, deduplication, and leakage detection."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Set, Tuple

REQUIRED_FIELDS = ("id", "text", "label", "label_name", "source", "split", "fp")
VALID_LABELS = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}


def fingerprint_text(text: str) -> str:
    """Compute SHA-256 fingerprint of alphanumeric-normalized lowercase text."""
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def deduplicate_and_resolve_conflicts(
    records: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Remove exact/near-duplicate fingerprints and drop conflicting-label records."""
    by_fp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        fp = rec.get("fp") or fingerprint_text(rec["text"])
        rec["fp"] = fp
        by_fp[fp].append(rec)

    cleaned: List[Dict[str, Any]] = []
    duplicates_removed = 0
    conflicting_dropped = 0

    for fp, group in by_fp.items():
        labels = {int(r["label"]) for r in group}
        if len(labels) > 1:
            conflicting_dropped += len(group)
            continue
        cleaned.append(group[0])
        duplicates_removed += len(group) - 1

    stats = {
        "input_count": len(records),
        "duplicates_removed": duplicates_removed,
        "conflicting_dropped": conflicting_dropped,
        "remaining": len(cleaned),
    }
    return cleaned, stats


def validate_record_schema(records: List[Dict[str, Any]], expected_split: str | None = None) -> Dict[str, Any]:
    """Validate schema, label integrity, and non-empty text across a split."""
    missing_fields_count = 0
    invalid_label_count = 0
    empty_text_count = 0
    mismatched_split_count = 0

    for rec in records:
        if any(field not in rec for field in REQUIRED_FIELDS):
            missing_fields_count += 1
            continue
        label = rec["label"]
        if not isinstance(label, int) or label not in VALID_LABELS:
            invalid_label_count += 1
        elif rec["label_name"] != VALID_LABELS[label]:
            invalid_label_count += 1
        if not isinstance(rec["text"], str) or not rec["text"].strip():
            empty_text_count += 1
        if expected_split and rec["split"] != expected_split:
            mismatched_split_count += 1

    passed = (
        len(records) > 0
        and missing_fields_count == 0
        and invalid_label_count == 0
        and empty_text_count == 0
        and mismatched_split_count == 0
    )
    return {
        "passed": passed,
        "record_count": len(records),
        "missing_fields_count": missing_fields_count,
        "invalid_label_count": invalid_label_count,
        "empty_text_count": empty_text_count,
        "mismatched_split_count": mismatched_split_count,
    }


def check_cross_split_leakage(
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    """Verify zero fingerprint overlap across train, val, and test splits."""
    train_fps: Set[str] = {r.get("fp") or fingerprint_text(r["text"]) for r in train_rows}
    val_fps: Set[str] = {r.get("fp") or fingerprint_text(r["text"]) for r in val_rows}
    test_fps: Set[str] = {r.get("fp") or fingerprint_text(r["text"]) for r in test_rows}

    return {
        "train_val_overlap": len(train_fps & val_fps),
        "train_test_overlap": len(train_fps & test_fps),
        "val_test_overlap": len(val_fps & test_fps),
    }


def compute_split_statistics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute class, source, and text length statistics for a split."""
    class_counts = Counter(r["label_name"] for r in rows)
    source_counts = Counter(r["source"] for r in rows)
    char_lengths = [len(r["text"]) for r in rows]
    word_lengths = [len(r["text"].split()) for r in rows]

    def _summary(vals: List[int]) -> Dict[str, float]:
        if not vals:
            return {"min": 0, "mean": 0.0, "p95": 0.0, "max": 0}
        s = sorted(vals)
        p95_idx = min(len(s) - 1, int(0.95 * len(s)))
        return {
            "min": s[0],
            "mean": round(sum(s) / len(s), 2),
            "p95": s[p95_idx],
            "max": s[-1],
        }

    return {
        "count": len(rows),
        "class_distribution": dict(class_counts),
        "source_distribution": dict(source_counts),
        "char_length": _summary(char_lengths),
        "word_length": _summary(word_lengths),
    }
