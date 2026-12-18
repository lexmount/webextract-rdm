# Table 2 & Minority-Class Reproducibility Breakdown

This document supplements **Table 2** (`ScrapeGraphAI-100k`) and **Section 4.3 / Figure 3** (`Zyte Products`) in *WebExtract-RDM: An Inspectable Dual-System Framework for Web Information Extraction* (WWW 2027) with full offline breakdowns computed from per-page evaluation JSONLs via [`audit_tools/compute_sgai_2708.py`](../audit_tools/compute_sgai_2708.py) and the frozen 100-item deduplication manifest [`audit_tools/sgai_2708_overlap_indices.json`](../audit_tools/sgai_2708_overlap_indices.json).

---

## 1. ScrapeGraphAI-100k: Full Disjoint Split (`n = 2,708`) + Flat (`n = 1,458`) / Nested (`n = 1,250`) Breakdown

- **Metric definitions**:
  - **Schema%**: Post-coercion strict JSON Schema compliance (`_coerce_parsed_by_schema`).
  - **Strict Value**: Page-averaged continuous `is_schema_compliant * value_score` (zeroed on any schema violation).
  - **Raw Value**: Page-averaged unconstrained upstream leaf `value_score` (ignores schema compliance).
- **Deduplication**: All `100` `(content, canonical_schema)` pairs present in `human_eval.parquet` (`n = 100`: `55` switchable flat + `45` nested) are physically excluded from `test.parquet` (`n = 2,808`), yielding **`test \ human_eval` (`n = 2,708`: `1,458` switchable flat + `1,250` nested)**.
- **Frozen routing threshold**: `τ = 0.15` selected on `human_eval`, frozen on `test \ human_eval`. On `flat_1458`, `Learned p_span Gate` escalates `1,162 / 1,458` (`79.70%`) flat queries to Focused S2 (`89.07%` overall across `2,708`), reducing total S2 tokens by **`8.74%`** (`13.43M` vs. `14.72M` Focused S2; `-16.53%` on flat S2 tokens).

### 1.1 `human_eval` (`n = 100`, including complete `SFT Direct` row)

| Method / Routing Policy | Schema% | Strict Value | Raw Value |
|:--|:--|--:|--:|
| `DeepSeek-v4.1-flash (Direct)` | 50.00% | 33.67% | 41.21% |
| `GPT-6-Luna (Direct)` | 62.00% | 38.77% | 46.79% |
| `Base Qwen4-35B-A3B (Direct)` (+ Guided-JSON) | **99.00%** | 43.37% | 43.37% |
| `SFT Qwen4-35B-A3B (Direct)` (+ Guided-JSON, same SFT weights) | 98.00% | 43.10% | 43.10% |
| `Force S1 on Flat` (`0%` flat S2; `45` nested on S2) | 95.00% | 33.56% | 34.42% |
| `Random Route` (call-matched `50/55 = 90.91%` flat S2) | 97.73% | 42.86% | 42.94% |
| `Learned p_span Gate (τ = 0.15)` (`50/55` flat S2) | 98.00% | **44.15%** | **44.15%** |
| `Focused System 2 (S1 → S2)` | 98.00% | 43.79% | 43.79% |

### 1.2 Disjoint `test \ human_eval` (`n = 2,708`) Split by `flat` (`n = 1,458`) vs. `nested` (`n = 1,250`)

| Method / Routing Policy | All `n = 2,708` (Sch. / Strict / Raw) | Switchable Flat `n = 1,458` (Sch. / Strict / Raw) | Fixed-S2 Nested `n = 1,250` (Sch. / Strict / Raw) |
|:--|:--|:--|:--|
| `DeepSeek-v4.1-flash (Direct)` | 46.68 / 27.65 / 34.62 | 38.07 / 22.77 / 31.29 | 56.72 / 33.33 / 38.51 |
| `GPT-6-Luna (Direct)` | 62.74 / 31.54 / 38.41 | 46.91 / 24.93 / 33.03 | 81.20 / 39.25 / 44.69 |
| `Base Qwen4-35B-A3B (Direct)` | 96.64 / 38.78 / 39.27 | 97.87 / 36.03 / 36.44 | 95.20 / 41.98 / 42.57 |
| `SFT Qwen4-35B-A3B (Direct)` | 96.90 / 39.02 / 39.45 | 97.81 / 35.81 / 36.17 | **95.84** / **42.78** / **43.28** |
| `Force S1 on Flat` (`0%` flat S2) | 96.34 / 30.15 / 30.53 | 96.98 / 19.37 / 19.81 | 95.60 / 42.72 / 43.04 |
| `Random Route` (`79.70%` flat S2, analytical) | 96.99 / 37.46 / 37.81 | 98.18 / 32.96 / 33.33 | 95.60 / 42.72 / 43.04 |
| `Learned p_span Gate (τ = 0.15)` | 97.08 / 37.82 / 38.20 | 98.35 / 33.63 / 34.05 | 95.60 / 42.72 / 43.04 |
| `Focused System 2 (S1 → S2)` | **97.16** / **39.33** / **39.66** | **98.49** / **36.42** / **36.77** | 95.60 / 42.72 / 43.04 |

### 1.3 Paired 10,000-Draw Bootstrap 95% Confidence Intervals (Strict Value, `seed = 1211`)

| Comparison | All `n = 2,708` (`Δ pp` [95% CI]) | Switchable Flat `n = 1,458` (`Δ pp` [95% CI]) | Fixed-S2 Nested `n = 1,250` (`Δ pp` [95% CI]) |
|:--|:--|:--|:--|
| `Learned Gate − Random Route` | `+0.36` `[-0.09, +0.80]` | `+0.67` `[-0.17, +1.49]` | `0.00` `[0.00, 0.00]` |
| `Learned Gate − Focused S2` | `-1.51` `[-2.02, -1.01]` | `-2.80` `[-3.73, -1.86]` | `0.00` `[0.00, 0.00]` |
| `Learned Gate − Force S1 on Flat` | `+7.68` `[+6.86, +8.53]` | `+14.26` `[+12.76, +15.76]` | `0.00` `[0.00, 0.00]` |
| `Focused S2 − Force S1 on Flat` | `+9.18` `[+8.21, +10.14]` | `+17.06` `[+15.32, +18.77]` | `0.00` `[0.00, 0.00]` |
| `Focused S2 − SFT Direct` (same weights) | `+0.31` `[-0.32, +0.94]` | `+0.62` `[-0.21, +1.46]` | `-0.06` `[-1.05, +0.89]` |
| `Focused S2 − Base Direct` | `+0.55` `[-0.28, +1.39]` | `+0.39` `[-0.64, +1.43]` | `+0.74` `[-0.58, +2.11]` |
| `SFT Direct − Base Direct` (same full-page prompt) | `+0.25` `[-0.49, +0.97]` | `-0.23` `[-1.14, +0.68]` | `+0.80` `[-0.36, +2.00]` |

> **Key takeaway**: On `flat_1458`, enabling S2 escalation yields `+14.26 pp` (`Learned Gate`) to `+17.06 pp` (`Focused S2`) over `Force S1`, whereas `Focused S2`, `SFT Direct`, and `Base Direct` perform comparably within 95% CI when all three use Guided-JSON. `Learned Gate` trims `8.74%` of total S2 tokens (`20.30%` fewer flat S2 calls) at a `-1.51 pp` (`-2.80 pp` on flat) accuracy tradeoff, with a positive point estimate over call-matched random routing (`+0.36 pp` overall / `+0.67 pp` on flat; 95% CI spans zero).

---

## 2. Zyte Products (140 Pages): Availability Per-Class Precision / Recall / F1

Gold class distribution on the official 140-page Zyte Products benchmark: **`InStock = 131`**, **`OutOfStock = 9`**.

| System | `OutOfStock` (`n = 9`) TP / FP / FN | `OutOfStock` P / R / F1 | `InStock` (`n = 131`) TP / FP / FN | `InStock` P / R / F1 |
|:--|:--|:--|:--|:--|
| `Base Qwen4-35B-A3B (Direct, shared-index)` | 8 / 8 / 1 | 50.00% / 88.89% / 64.00% | 107 / 1 / 24 | 99.07% / 81.68% / 89.54% |
| `A: Base Single-Step` | 8 / 6 / 1 | 57.14% / 88.89% / 69.57% | 120 / 1 / 11 | 99.17% / 91.60% / 95.24% |
| `B: Base Recursive` | 9 / 6 / 0 | 60.00% / 100.00% / **75.00%** | 119 / 0 / 12 | 100.00% / 90.84% / 95.20% |
| `C: SFT Single-Step` | 7 / 6 / 2 | 53.85% / 77.78% / 63.64% | 124 / 2 / 7 | 98.41% / 94.66% / 96.50% |
| **`D: WebExtract-RDM (SFT Recursive)`** | **7 / 4 / 2** | **63.64% / 77.78% / 70.00%** | **126 / 2 / 5** | **98.44% / 96.18% / 97.30%** |

> On the `9`-page `OutOfStock` minority class, `WebExtract-RDM` raises precision over shared-index Base Direct (`63.64%` vs. `50.00%`, halving false-positive OutOfStock flags from `8` to `4` — e.g., page `bd3f5662` in Figure 2) and improves minority-class F1 from `64.00%` to `70.00%`, while lifting `InStock` recall from `81.68%` to `96.18%` (`97.30%` F1).
