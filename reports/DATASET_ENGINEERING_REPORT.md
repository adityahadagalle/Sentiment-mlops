# Dataset Engineering & Audit Report

**Dataset Version:** `v2.0.0`  
**Acquisition Mode:** `preserved_approved_v2_splits`  
**Random Seed:** `42`

## 1. Cross-Split Leakage Verification

| Split Pair | Fingerprint Overlap | Status |
|---|---:|---|
| `train_val_overlap` | 0 | PASS (Zero Leakage) |
| `train_test_overlap` | 0 | PASS (Zero Leakage) |
| `val_test_overlap` | 0 | PASS (Zero Leakage) |

## 2. Schema Validation Summary

| Split | Records | Missing Fields | Invalid Labels | Empty Texts | Status |
|---|---:|---:|---:|---:|---|
| `train` | 19698 | 0 | 0 | 0 | PASS |
| `val` | 2121 | 0 | 0 | 0 | PASS |
| `test` | 3232 | 0 | 0 | 0 | PASS |
| `test_amazon` | 1022 | 0 | 0 | 0 | PASS |
| `test_sst` | 2210 | 0 | 0 | 0 | PASS |

## 3. Split Statistics & Class Distributions

| Split | Total | NEGATIVE | NEUTRAL | POSITIVE | Mean Words | P95 Words |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 19698 | 6780 | 5845 | 7073 | 45.2 | 159 |
| `val` | 2121 | 769 | 568 | 784 | 42.3 | 151 |
| `test` | 3232 | 1253 | 730 | 1249 | 33.68 | 101 |
| `test_amazon` | 1022 | 341 | 341 | 340 | 65.01 | 232 |
| `test_sst` | 2210 | 912 | 389 | 909 | 19.19 | 35 |
