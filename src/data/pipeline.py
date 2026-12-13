"""Reproducible Data Engineering Pipeline for Amazon Reviews 2023 + SST-5.

Supports two reproducible modes:
1. Preserving approved held-out splits when available (for fair baseline comparison)
   while validating schema, fingerprints, and zero cross-split leakage.
2. Full from-source acquisition from Hugging Face (SetFit/sst5 and McAuley-Lab/Amazon-Reviews-2023)
   with HTML/Unicode cleaning, deduplication, conflict resolution, and stratified splitting.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import yaml
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.data.preprocessing import PreprocessingConfig, TextPreprocessor
from src.data.validation import (
    VALID_LABELS,
    check_cross_split_leakage,
    compute_split_statistics,
    deduplicate_and_resolve_conflicts,
    fingerprint_text,
    validate_record_schema,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("sentiment_mlops.data")


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def map_amazon_rating(rating: Any) -> int | None:
    try:
        r = float(rating)
    except (TypeError, ValueError):
        return None
    if r in (1.0, 2.0):
        return 0
    if r == 3.0:
        return 1
    if r in (4.0, 5.0):
        return 2
    return None


def map_sst5_label(label: Any) -> int | None:
    try:
        lv = int(label)
    except (TypeError, ValueError):
        return None
    if lv in (0, 1):
        return 0
    if lv == 2:
        return 1
    if lv in (3, 4):
        return 2
    return None


def _build_preprocessor(cfg: Dict[str, Any]) -> TextPreprocessor:
    p = cfg["preprocessing"]
    return TextPreprocessor(
        PreprocessingConfig(
            normalize_unicode=bool(p.get("normalize_unicode", True)),
            unescape_html_entities=bool(p.get("unescape_html_entities", True)),
            remove_html_tags=bool(p.get("remove_html_tags", True)),
            remove_urls=bool(p.get("remove_urls", True)),
            remove_emails=bool(p.get("remove_emails", True)),
            handle_emojis=bool(p.get("handle_emojis", False)),
            preserve_sentiment_punctuation=bool(p.get("preserve_sentiment_punctuation", True)),
            lowercase=bool(p.get("lowercase", False)),
            normalize_whitespace=bool(p.get("normalize_whitespace", True)),
            min_chars=int(p.get("min_chars", 10)),
            min_tokens=int(p.get("min_tokens", 2)),
        )
    )


def _acquire_from_approved(approved_dir: Path, pre: TextPreprocessor) -> Dict[str, List[Dict[str, Any]]]:
    """Import approved splits verbatim, normalizing schema fields if needed."""
    logger.info("Importing approved dataset splits from %s", approved_dir)
    splits: Dict[str, List[Dict[str, Any]]] = {}
    file_map = {
        "train": "train.jsonl",
        "val": "val.jsonl",
        "test": "test.jsonl",
        "test_amazon": "test_amazon.jsonl",
        "test_sst": "test_sst.jsonl",
    }
    for split_key, filename in file_map.items():
        rows = load_jsonl(approved_dir / filename)
        normalized: List[Dict[str, Any]] = []
        for idx, r in enumerate(rows):
            text = str(r["text"])
            label = int(r["label"])
            normalized.append(
                {
                    "id": str(r.get("id", f"{split_key}_{idx}")),
                    "text": text,
                    "label": label,
                    "label_name": r.get("label_name", VALID_LABELS[label]),
                    "source": str(r.get("source", "unknown")),
                    "split": split_key if split_key in ("train", "val", "test") else "test",
                    "fp": r.get("fp") or fingerprint_text(text),
                }
            )
        splits[split_key] = normalized
    return splits


def _acquire_from_source(cfg: Dict[str, Any], pre: TextPreprocessor) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Acquire SetFit/sst5 and McAuley-Lab/Amazon-Reviews-2023 directly from Hugging Face."""
    seed = int(cfg.get("seed", 42))
    acq = cfg["acquisition"]
    ds_sst = load_dataset(acq["sst5_dataset"])
    sst_splits: Dict[str, List[Dict[str, Any]]] = {}
    sst_fps_all: Set[str] = set()
    acquisition_stats: Dict[str, Any] = {"sst5": {}, "amazon": {}}

    for hf_split, out_split in (("train", "train"), ("validation", "val"), ("test", "test")):
        raw_rows = ds_sst[hf_split]
        cleaned_rows: List[Dict[str, Any]] = []
        for idx, ex in enumerate(raw_rows):
            label = map_sst5_label(ex.get("label"))
            if label is None:
                continue
            text = pre.clean_text(str(ex.get("text", "")))
            if not pre.is_valid_length(text):
                continue
            fp = fingerprint_text(text)
            cleaned_rows.append(
                {
                    "id": f"sst5_{out_split}_{idx}",
                    "text": text,
                    "label": label,
                    "label_name": VALID_LABELS[label],
                    "source": "sst5",
                    "split": out_split,
                    "fp": fp,
                }
            )
        deduped, dedup_stats = deduplicate_and_resolve_conflicts(cleaned_rows)
        sst_splits[out_split] = deduped
        sst_fps_all.update(r["fp"] for r in deduped)
        acquisition_stats["sst5"][out_split] = dedup_stats

    # Stream Amazon Reviews 2023 across configured categories
    per_class_cap = int(acq.get("amazon_per_class_cap", 3500))
    categories: Dict[str, str] = acq["amazon_categories"]
    per_cat_cap = (per_class_cap // len(categories)) + 50
    amazon_collected: List[Dict[str, Any]] = []
    class_counts = Counter()

    for cat_name, url in categories.items():
        cat_counts = Counter()
        ds_amz = load_dataset("json", data_files=url, split="train", streaming=True)
        for idx, ex in enumerate(ds_amz):
            if all(cat_counts[c] >= per_cat_cap for c in (0, 1, 2)):
                break
            label = map_amazon_rating(ex.get("rating"))
            if label is None or cat_counts[label] >= per_cat_cap:
                continue
            title = (ex.get("title") or "").strip()
            body = (ex.get("text") or "").strip()
            raw_text = f"{title}. {body}" if title and body else (body or title)
            text = pre.clean_text(raw_text)
            if not pre.is_valid_length(text):
                continue
            fp = fingerprint_text(text)
            if fp in sst_fps_all:
                continue
            amazon_collected.append(
                {
                    "id": f"amz_{cat_name}_{idx}",
                    "text": text,
                    "label": label,
                    "label_name": VALID_LABELS[label],
                    "source": f"amazon_2023_{cat_name}",
                    "split": "pending",
                    "fp": fp,
                }
            )
            cat_counts[label] += 1
            class_counts[label] += 1

    amz_deduped, amz_dedup_stats = deduplicate_and_resolve_conflicts(amazon_collected)
    acquisition_stats["amazon"]["dedup"] = amz_dedup_stats

    # Stratified train / val / test split on Amazon
    ratios = acq["split_ratios"]
    val_test_ratio = float(ratios["val"]) + float(ratios["test"])
    amz_labels = [r["label"] for r in amz_deduped]
    amz_train, amz_temp = train_test_split(
        amz_deduped, test_size=val_test_ratio, stratify=amz_labels, random_state=seed
    )
    rel_test = float(ratios["test"]) / val_test_ratio
    amz_val, amz_test = train_test_split(
        amz_temp, test_size=rel_test, stratify=[r["label"] for r in amz_temp], random_state=seed
    )

    for r in amz_train:
        r["split"] = "train"
    for r in amz_val:
        r["split"] = "val"
    for r in amz_test:
        r["split"] = "test"

    splits = {
        "train": sst_splits["train"] + amz_train,
        "val": sst_splits["val"] + amz_val,
        "test": sst_splits["test"] + amz_test,
        "test_amazon": amz_test,
        "test_sst": sst_splits["test"],
    }
    return splits, acquisition_stats


def _render_markdown_report(audit: Dict[str, Any]) -> str:
    lines = [
        "# Dataset Engineering & Audit Report",
        "",
        f"**Dataset Version:** `{audit['dataset_version']}`  ",
        f"**Acquisition Mode:** `{audit['acquisition_mode']}`  ",
        f"**Random Seed:** `{audit['seed']}`",
        "",
        "## 1. Cross-Split Leakage Verification",
        "",
        "| Split Pair | Fingerprint Overlap | Status |",
        "|---|---:|---|",
    ]
    leak = audit["leakage"]
    for k, v in leak.items():
        status = "PASS (Zero Leakage)" if v == 0 else "FAIL"
        lines.append(f"| `{k}` | {v} | {status} |")

    lines.extend([
        "",
        "## 2. Schema Validation Summary",
        "",
        "| Split | Records | Missing Fields | Invalid Labels | Empty Texts | Status |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for split_name, val_res in audit["schema_validation"].items():
        status = "PASS" if val_res["passed"] else "FAIL"
        lines.append(
            f"| `{split_name}` | {val_res['record_count']} | {val_res['missing_fields_count']} | "
            f"{val_res['invalid_label_count']} | {val_res['empty_text_count']} | {status} |"
        )

    lines.extend([
        "",
        "## 3. Split Statistics & Class Distributions",
        "",
        "| Split | Total | NEGATIVE | NEUTRAL | POSITIVE | Mean Words | P95 Words |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for split_name, st in audit["splits"].items():
        cd = st["class_distribution"]
        wl = st["word_length"]
        lines.append(
            f"| `{split_name}` | {st['count']} | {cd.get('NEGATIVE', 0)} | {cd.get('NEUTRAL', 0)} | "
            f"{cd.get('POSITIVE', 0)} | {wl['mean']} | {wl['p95']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_data_pipeline(config_path: Path) -> Dict[str, Any]:
    cfg = load_yaml_config(config_path)
    pre = _build_preprocessor(cfg)
    paths = cfg["paths"]
    processed_dir = Path(paths["processed_dir"])
    approved_dir = Path(paths["approved_splits_dir"])

    if cfg["acquisition"].get("prefer_approved_splits", True) and (approved_dir / "train.jsonl").exists():
        splits = _acquire_from_approved(approved_dir, pre)
        acq_mode = "preserved_approved_v2_splits"
        acq_stats: Dict[str, Any] = {"source": str(approved_dir)}
    else:
        splits, acq_stats = _acquire_from_source(cfg, pre)
        acq_mode = "from_huggingface_source"

    # Save processed splits
    save_jsonl(splits["train"], processed_dir / "train.jsonl")
    save_jsonl(splits["val"], processed_dir / "val.jsonl")
    save_jsonl(splits["test"], processed_dir / "test.jsonl")
    save_jsonl(splits["test_amazon"], processed_dir / "test_amazon.jsonl")
    save_jsonl(splits["test_sst"], processed_dir / "test_sst.jsonl")

    # Validate schemas and cross-split leakage
    schema_validation = {
        "train": validate_record_schema(splits["train"], expected_split="train"),
        "val": validate_record_schema(splits["val"], expected_split="val"),
        "test": validate_record_schema(splits["test"], expected_split="test"),
        "test_amazon": validate_record_schema(splits["test_amazon"], expected_split="test"),
        "test_sst": validate_record_schema(splits["test_sst"], expected_split="test"),
    }
    leakage = check_cross_split_leakage(splits["train"], splits["val"], splits["test"])

    if any(v > 0 for v in leakage.values()):
        raise RuntimeError(f"Data leakage detected across splits: {leakage}")
    if not all(v["passed"] for v in schema_validation.values()):
        raise RuntimeError(f"Schema validation failed: {schema_validation}")

    audit = {
        "dataset_version": cfg["dataset_version"],
        "seed": cfg["seed"],
        "acquisition_mode": acq_mode,
        "acquisition_stats": acq_stats,
        "leakage": leakage,
        "schema_validation": schema_validation,
        "splits": {name: compute_split_statistics(rows) for name, rows in splits.items()},
    }

    audit_json_path = Path(paths["audit_json"])
    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    report_md_path = Path(paths["audit_report_md"])
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(_render_markdown_report(audit))

    logger.info("Data pipeline completed successfully. Audit saved to %s", audit_json_path)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SentimentAI MLOps data pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/data_config.yaml"))
    args = parser.parse_args()
    run_data_pipeline(args.config)


if __name__ == "__main__":
    main()
