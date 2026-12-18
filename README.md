# WebExtract-RDM: An Inspectable Dual-System Framework for Web Information Extraction

<p align="left">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-16a34a" alt="License"></a>
  <a href="https://huggingface.co/Lexmount/WebExtract-RDM"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-WebExtract--RDM-f59e0b" alt="Model"></a>
  <a href="https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo"><img src="https://img.shields.io/badge/%F0%9F%95%B8%EF%B8%8F_Live_Demo-Hugging_Face_Space-2563eb" alt="Demo"></a>
  <a href="docs/SFT_DATA_PROVENANCE.md"><img src="https://img.shields.io/badge/Audit-SFT_Provenance_%26_Zero_Leakage-059669" alt="Provenance"></a>
</p>

**WebExtract-RDM** is an open, Apache-2.0 dual-system framework, merged sparse MoE decision checkpoint (`35B` total / `~2.97B` active parameters per token, fine-tuned from `Qwen/Qwen4-35B-A3B`), and benchmark evaluation suite for **inspectable, schema-constrained structured web information extraction**.

A single deployed checkpoint serves both:
- **System-1 (`/v1/decide`)**: Temperature-calibrated 1-token recursive selection over a deterministic 4-channel provenance index + exact `O(m²)` expected-F1 (GFM) set decoding (`0` free-form generation tokens), logging every candidate probability and evidence channel.
- **Focused System-2 (`/v1/chat/completions`)**: Constrained Guided-JSON generation over System-1 selected blocks (pruned on `>38k`-char pages, compact blocks otherwise), invoked directly for nested schemas and dynamically via a calibrated `p_span` gate (`τ = 0.15`) for flat sub-span synthesis.

![WebExtract-RDM Dual-System Architecture](assets/fig1_architecture.png)

---

## 1. Standard Web Extraction & QA (Pure System-1 · `0` Generation Tokens)

Across six public flat/scalar-array suites (8 evaluation columns), **WebExtract-RDM** runs via **100% Pure System-1 Recursive Decisions (`0` free-form generation tokens)** — outscoring each shared-index direct LLM on `≥7/8` metrics and topping six external decision backends under identical RDM orchestration on `7/8` columns:

![Pillar 1: Standard Web Extraction & QA Benchmarks](assets/fig2_pillar1_standard_benchmarks.png)

| System / Decision Backend | Zyte Price | Zyte SKU | Zyte Avail. | SWDE-8k\* | LiveWeb-IE | Exp. SWDE | NewsXLM | WebSRC Dev |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| `Base Qwen4-35B-A3B (Direct)` | 91.04 | 73.99 | 87.12 | 69.64 | 35.98 | 83.76 | 56.45 | 87.16 |
| `DeepSeek-v4.1-flash (Direct)` | 91.0‡ | 74.0‡ | 83.21 | 69.91 | 39.87 | 67.34 | 50.43 | 80.94 |
| `GPT-6-Luna (Direct)` | 90.30 | 66.18 | 79.38 | 71.77 | 52.12 | 80.70 | 61.89 | **89.19** |
| `AutoTrust JEV-35B` | 87.02 | 61.00 | 88.06 | 57.13 | 39.88 | 58.91 | 53.83 | 73.86 |
| `Typesafe JEV` | 88.64 | 65.41 | 88.24 | 63.58 | 38.12 | 74.10 | 56.59 | 84.14 |
| `Wald-26B-A4B` | 90.30 | 77.49 | 90.11 | 75.16 | 47.39 | 72.02 | 60.18 | 80.03 |
| `AutoTrust JEV-27B` | 91.32 | 69.63 | 92.81 | 76.88 | 47.62 | 66.81 | 61.28 | 80.00 |
| `GPT-6-Luna Decisions` | 89.73 | 70.15 | 87.12 | 78.18 | 47.92 | 58.81 | 64.20 | 83.81 |
| `Perplexity PPLX-Decider` | **92.48** | 74.63 | 92.31 | 83.60 | 52.10 | 76.82 | 67.90 | 80.25 |
| **`WebExtract-RDM (Ours)`** | 90.98 | **78.83** | **95.34** | **85.15** | **52.98** | **87.14** | **70.18** | 87.43 |
| *Δ vs. Base Qwen4 Direct* | -0.06 | +4.84 | +8.22 | +15.52 | +17.01 | +3.38 | +13.73 | +0.27 |

> \* **SWDE-8k**: Official 8,000-page protocol (`80` sites × first `100` pages, AutoScraper macro F1 over `320` site-attribute pairs; `WebExtract-RDM` SIGIR'11 page-hit F1 is `88.50%`). **Zyte 3-Field Macro-F1**: `88.38%` = Price `90.98%`, SKU `78.83%`, Availability `95.34%` (vs. Base Qwen4 Direct `91.04% / 73.99% / 87.12%`, full-page exact match `67.86%` vs. `44.29%–57.14%`; recursive selection cuts SFT inference tokens `47.1%` vs. single-step selection). ‡ Reported to one decimal place in source report.

**Recorded Figure 2 Trace (`Zyte` page `bd3f5662`)**: Inspect the verbatim BF16 (`T_choice = 1.124308`) 5-call System-1 trace vs. shared-index Base Direct failure (`9,769/5` vs. `11,291/21` tokens) in [`examples/bd3f5662_trace.json`](examples/bd3f5662_trace.json), or verify every probability locally on CPU via `python examples/quickstart_cpu.py`.

---

## 2. Complex Nested Schemas & On-Demand System-2 Routing (`ScrapeGraphAI-100k`)

When user schemas contain **deeply nested `array_of_objects` (`$defs`)** or require **free-form sub-span synthesis**, unconstrained external LLMs fail `37.3%–53.3%` of JSON schemas. **WebExtract-RDM** routes nested schemas directly to **Focused System-2 (Guided-JSON)** and gates flat queries via a calibrated `p_span` head (`τ = 0.15`, selected on `human_eval`, frozen on disjoint `test \ human_eval`). Enabling flat System-2 lifts strict Value by `+7.67 pt` (Gate) to `+9.18 pt` (Focused S2) over forcing System-1 on flat queries, while `p_span` gating saves `8.74%` of System-2 tokens (`-20.3%` flat S2 calls, `-1.51 pt`) relative to Focused S2. On byte-identical prompts (`13.66M` tok), same-weight `SFT Direct` (`39.02%`) and `Focused System-2` (`39.33%`, `13.86M` prompt tok) are statistically comparable (`+0.31 pt`, 95% CI `[-0.32, +0.94]`), showing high compliance stems primarily from Guided-JSON and System-2 provides reachability for synthesis queries.

![Pillar 2: ScrapeGraphAI-100k Constrained Generation & Calibrated p_span Gating](assets/fig3_pillar2_scrapegraph_s2.png)

| Split | Method / Routing Policy | Schema Compliance | Strict Value | Raw Value |
|:--|:--|--:|--:|--:|
| **`human_eval`** ($n=100$) | `DeepSeek-v4.1-flash (Shared-Index Direct)` | 50.00% | 33.67% | 41.21% |
| **`human_eval`** ($n=100$) | `GPT-6-Luna (Shared-Index Direct)` | 62.00% | 38.77% | 46.79% |
| **`human_eval`** ($n=100$) | `Base Qwen4-35B-A3B (Shared-Index Direct + Guided-JSON)` | **99.00%** | 43.37% | 43.37% |
| **`human_eval`** ($n=100$) | `SFT Qwen4-35B-A3B (Shared-Index Direct + Guided-JSON)` | 98.00% | 43.10% | 43.10% |
| **`human_eval`** ($n=100$) | `WebExtract-RDM: Force S1 on Flat (0% flat S2)` | 95.00% | 33.56% | 34.42% |
| **`human_eval`** ($n=100$) | `WebExtract-RDM: Random Route (call-matched 50/55 S2)` | 97.73% | 42.86% | 42.94% |
| **`human_eval`** ($n=100$) | **`WebExtract-RDM: Learned p_span Gate (τ = 0.15)`** | 98.00% | **44.15%** | **44.15%** |
| **`human_eval`** ($n=100$) | **`WebExtract-RDM: Focused System 2 (S1 → S2)`** | 98.00% | 43.79% | 43.79% |
| **`test \ human_eval`** ($n=2,708$) | `DeepSeek-v4.1-flash (Shared-Index Direct)` | 46.68% | 27.65% | 34.62% |
| **`test \ human_eval`** ($n=2,708$) | `GPT-6-Luna (Shared-Index Direct)` | 62.74% | 31.54% | 38.41% |
| **`test \ human_eval`** ($n=2,708$) | `Base Qwen4-35B-A3B (Shared-Index Direct + Guided-JSON)` | 96.64% | 38.78% | 39.27% |
| **`test \ human_eval`** ($n=2,708$) | `SFT Qwen4-35B-A3B (Shared-Index Direct + Guided-JSON)` | 96.90% | 39.02% | 39.45% |
| **`test \ human_eval`** ($n=2,708$) | `WebExtract-RDM: Force S1 on Flat (0% flat S2)` | 96.34% | 30.15% | 30.53% |
| **`test \ human_eval`** ($n=2,708$) | `WebExtract-RDM: Random Route (79.7% flat S2, analytical)` | 96.99% | 37.46% | 37.81% |
| **`test \ human_eval`** ($n=2,708$) | **`WebExtract-RDM: Learned p_span Gate (τ = 0.15, -8.74% S2 tok)`** | 97.08% | 37.82% | 38.20% |
| **`test \ human_eval`** ($n=2,708$) | **`WebExtract-RDM: Focused System 2 (S1 → S2)`** | **97.16%** | **39.33%** | **39.66%** |

> *Offline Reproducibility*: Full flat (`n = 1,458`) vs. nested (`n = 1,250`) splits, 10,000-draw paired Bootstrap 95% CIs (`Gate vs. Random`, `Gate vs. Focused S2`, `Focused S2 vs. SFT/Base Direct`), and Zyte `OutOfStock` (`n = 9`) minority-class P/R/F1 are documented in [`docs/TABLE2_REPRODUCIBILITY.md`](docs/TABLE2_REPRODUCIBILITY.md) and reproduced by [`audit_tools/compute_sgai_2708.py`](audit_tools/compute_sgai_2708.py) + [`audit_tools/sgai_2708_overlap_indices.json`](audit_tools/sgai_2708_overlap_indices.json). Full SFT provenance and `LeakageGuard` zero-overlap audit (`843` domains / `8,990` URLs / `38,416` HTML SHA-256 hashes) are documented in [`docs/SFT_DATA_PROVENANCE.md`](docs/SFT_DATA_PROVENANCE.md).

---

## 3. Quickstart

### A. Zero-GPU CPU Quickstart (~1 second on any laptop)
Inspect the deterministic 4-channel DOM parser, run exact `O(m²)` GFM expected-F1 set decoding, and verify every probability & token count in Paper Figure 2 (`examples/bd3f5662_trace.json`) without a GPU:

```bash
git clone https://github.com/lexmount/webextract-rdm.git
cd webextract-rdm
pip install -e .
python examples/quickstart_cpu.py
```

### B. Single-GPU (`TP=1`, 80 GB) Live vLLM Engine + Interactive Demo
```bash
pip install -e ".[demo]"
MODEL_DIR="/path/to/WebExtract-RDM"

docker run -d --init --name webextract-rdm \
  --gpus '"device=0"' --network host --ipc host \
  -v "$(pwd):/workspace" -v "$MODEL_DIR:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=0 -e JEV_DECIDE_HEAD_DIR=/model \
  --entrypoint python3 vllm/vllm-openai:qwen4 \
  /workspace/webextract/serve_decide_qwen4.py \
  --model /model --served-model-name Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 18504 --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 32768 --gpu-memory-utilization 0.93 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256 \
  --language-model-only --trust-remote-code \
  --logprobs-mode processed_logits --max-logprobs 24 \
  --trust-request-chat-template --max-num-seqs 32 \
  --max-num-batched-tokens 16384 --async-scheduling \
  --engram-config '{"cpu_offload": true}' \
  --prefix-cache-retention-interval 1088 \
  --enable-mamba-shared-prefix-checkpoint --disable-flashinfer-autotune

WE_VLLM_ENDPOINTS="http://127.0.0.1:18504" python demo/app.py
```

---

## 4. Reproducing Official Benchmarks

All evaluation harnesses call unmodified upstream scorers and emit per-page JSONL records for paired bootstrap CIs:

- **SWDE Official 8,000-Page Protocol**: `python -m webextract.eval_swde_official_8000 --swde-raw-dir ./data/swde_raw --swde-gt-dir ./data/swde_gt --endpoints http://127.0.0.1:18504 --out-dir ./results/swde_8000`
- **Zyte Products (140 pages, 2×2 ablation)**: `python -m webextract.eval_zyte140_2x2_ablation --zyte-root ./data/zyte --out-dir ./results/zyte140_2x2`
- **ScrapeGraphAI-100k Paired Gate & Offline Table 2 Scorer**:
  - Run inference: `python -m webextract.eval_paired_s1_s2_gate --parquet ./data/human_eval.parquet --mode paired_dual --endpoints http://127.0.0.1:18504 --out-dir ./results/paired_gate`
  - Offline Table 2 (`n = 2,708` disjoint complement + `flat/nested` splits + 10k paired Bootstrap CIs): `python audit_tools/compute_sgai_2708.py --sgai-dir ./data/scrapegraph100k --results-dir ./results/sgai_test_2808 --tau 0.15`
- **LiveWeb-IE (15 sites / 342 queries)**, **Expanded-SWDE (21 sites)**, **NewsXLM (6 languages, 2,916 pages)** & **WebSRC Dev (913 pages)**: see `webextract/eval_*_1to1.py` and `audit_tools/audit.py`.

---

## 5. Licensing, Attribution & Privacy Boundaries

| Component | License / Terms | Scope & Boundaries |
|:--|:--|:--|
| **Framework Code, Audit & Eval Harnesses** | [Apache-2.0](LICENSE) | All original parser, RDM engine, GFM decoder, vLLM serving, demo, and evaluation scripts in this repository. |
| **Released `WebExtract-RDM` Checkpoint** | [Apache-2.0](LICENSE) | Fine-tuned and linearly merged (`0.55 / 0.45`) **WebExtract-RDM** BF16 weights (`decision_head.json`, `calibration.json`), derived from Apache-2.0 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (not raw base weights). |
| **Third-Party Benchmarks & Raw Webpages** | Upstream terms apply | This repository **does not redistribute third-party HTML**. Users obtain datasets from official upstream sources; note that `LiveWeb-IE` is restricted to **non-commercial academic research**. Only manifests, scripts, and SHA-256 verification tools are provided. |
| **Online Public Demo Privacy** | Rate-limited self-hosted | Submitted HTML/Schemas are processed in memory on our self-hosted GPU backend (`no third-party LLM API calls`), **zero HTML payloads are persisted to disk**, and outbound URL fetching is disabled (SSRF-free). |

---

## Citation

```bibtex
@inproceedings{bian2027webextractrdm,
  title     = {WebExtract-RDM: An Inspectable Dual-System Framework for Web Information Extraction},
  author    = {Chao Bian and Xianghui Sun and Chenrui Shi and Feng Wang and Min Zhang},
  booktitle = {Companion Proceedings of The Web Conference 2027 (WWW '27)},
  year      = {2027},
  address   = {Dublin, Ireland}
}
```
