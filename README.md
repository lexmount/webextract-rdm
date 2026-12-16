# WebExtract-RDM: Calibrated Recursive Decision & Dual-System Web Extraction

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-WebExtract--RDM-yellow)](https://huggingface.co/Lexmount/WebExtract-RDM)
[![Interactive Demo](https://img.shields.io/badge/%F0%9F%95%B8%EF%B8%8F%20Demo-Gradio%20Space-blue)](https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo)

**WebExtract-RDM** is an open-source, Apache-2.0 licensed software resource, calibrated recursive decision model, and benchmark evaluation suite for **schema-constrained structured web information extraction**. Rather than passing raw HTML directly into unconstrained autoregressive decoding, WebExtract-RDM decomposes extraction into:

1. **Deterministic 4-Channel HTML/DOM Parsing (`webextract/parser.py`)**: Extracts semantic DOM blocks & verbatim leaf text nodes, resolved HTML attributes (`@href`, `@src`, `@data-*`), embedded structured metadata (`JSON-LD`, `Microdata`, `OpenGraph`, script KV), and repeated structural path groups / 2D tables in pure Python stdlib (~5–15 ms/page).
2. **Calibrated System-1 Recursive Decision Model (`webextract/rdm_extractor.py` + `webextract/set_decoder.py`)**: Executes single-forward-pass calibrated `/v1/decide` choices (`choice` / `noul`) over a shared page prefix, exact $O(m^2)$ GFM Bayes Set Decoding for multi-value lists, and epistemic separation between scope expansion (`EXPAND_SCOPE`) and null abstention (`ABSTAIN_NULL`).
3. **Dynamic `p_span` System-1 ↔ Focused System-2 Routing**: Routes verbatim scalar/list extraction to pure System-1 (`0` autoregressive generation tokens) while delegating inner prose sub-spans, conditional filtering, and nested `array_of_objects` schemas to Focused System-2 Guided-JSON over only the RDM-pruned blocks.
4. **Pluggable Decision Backend Arena (`webextract/eval_decider_arena.py`)**: Evaluates local vLLM checkpoints, open-weights decision models (`Wald-26B-A4B`, `JEV-27B`, `JEV-35B`), commercial decision APIs, and equal-evidence direct LLM baselines (`Base Qwen4-35B-A3B`, `deepseek-v4.1-flash`, `gpt-6-luna`) under identical 4-channel inputs and official upstream scorers.

---

## 1. Standard Web Extraction & QA Benchmarks (Pure System-1 · `0` Generation Tokens)

On standard structured web extraction and structural reading comprehension benchmarks where target values reside verbatim in DOM nodes, HTML attributes, embedded JSON-LD, or 2D tables, **WebExtract-RDM** executes purely via **System-1 Recursive Decisions (`0` autoregressive generation calls)**:

| Official Public Benchmark | Scale & Protocol | Official Primary Metric | Base Backbone Direct | External Direct (`gpt-6-luna` / `deepseek-v4.1-flash`) | Best Open-Weights Decider (`JEV-27B` / `Wald-26B`) | **WebExtract-RDM (Ours)** |
|:--|:--|:--|--:|--:|--:|--:|
| **SWDE** | 8,000 pages (8 domains × 80 sites × first 100 pages) | AutoScraper Macro-F1 | 69.64% | 71.77% / 69.91% | 76.88% / 75.16% | **85.15%** |
| **Zyte** | 140 product pages (official `ground-truth.json`) | Full-Page Exact (Stock F1) | 57.14% (87.12%) | 44.29% / 55.00% | — (92.81% / 90.11%) | **67.86% (95.34%)** |
| **LiveWeb-IE** | 15 sites / 4,690 live pages / 342 queries | Query Macro-F1 | 29.49% | — | 40.88% / 41.45% | **54.15%** |
| **Expanded-SWDE** | 21 sites × 100 pages = 2,100 pages (297 attrs) | Site-Attribute Macro-F1 | 83.76% | — | 66.81% / 72.02% | **87.14%** |
| **NewsXLM** | 6 languages (`ar/de/en/ko/ru/zh`), 2,916 pages | 5-Attribute Macro-F1 | 56.45% | — | 61.28% / 60.18% | **70.18%** |
| **WebSRC Dev** | 20 unseen sites, 913 pages / 52,826 QAs | Exact Match (EM) | 87.16% | — | 80.00% / 80.03% | **87.43%** |
| **Zyte Articles** | 181 multi-domain news articles | Article Body Word-F1 | 96.65% | — | 93.29% / 92.21% | **96.19%** |

---

## 2. Complex Nested Schemas & RDM-Guided System-2 (`ScrapeGraphAI-100k`)

When user schemas contain **deeply nested `array_of_objects` (`$defs`)** or require **free-form sub-span synthesis**, unconstrained direct LLM generation suffers from severe JSON Schema violations and full-page DOM distraction. **WebExtract-RDM** first prunes unrelated DOM blocks via System-1 RDM (`>70%` context reduction), then applies a calibrated `p_span` gate (`τ = 0.15`) to route complex synthesis queries to Focused System-2 Guided-JSON over only the selected blocks:

| Split & Scale | Method | Schema Compliance | Strict Schema-Valid Score | Loose Value Score | Latency |
|:--|:--|--:|--:|--:|--:|
| **`human_eval`** ($n=100$) | `deepseek-v4.1-flash` (Equal-Evidence Direct) | 50.00% | 33.67% | 41.21% | 37.39s |
| **`human_eval`** ($n=100$) | `gpt-6-luna` (`reasoning='low'`, Equal-Evidence Direct) | 62.00% | 38.77% | 46.79% | 41.41s |
| **`human_eval`** ($n=100$) | Same-Backbone Full-Page Direct (+ Guided-JSON) | **99.00%** | 43.37% | 43.37% | 45.21s |
| **`human_eval`** ($n=100$) | **WebExtract-RDM: Focused System-2** (S1 Prune → S2) | 98.00% | 43.79% | 43.79% | **18.56s (`2.4×` faster)** |
| **`human_eval`** ($n=100$) | **WebExtract-RDM: `p_span` Dynamic Gate (`τ = 0.15`)** | 98.00% | **44.15%** | 44.15% | **18.78s (`2.4×` faster)** |
| **`test`** ($n=2,808$) | `deepseek-v4.1-flash` (Equal-Evidence Direct) | 46.58% | 27.52% | 34.45% | 554.9s |
| **`test`** ($n=2,808$) | `gpt-6-luna` (`reasoning='low'`, Equal-Evidence Direct) | 62.64% | 31.51% | 38.37% | 1743.5s |
| **`test`** ($n=2,808$) | Same-Backbone Full-Page Direct (+ Guided-JSON) | 96.72% | 38.71% | 39.19% | 1050.4s |
| **`test`** ($n=2,808$) | **WebExtract-RDM: `p_span` Dynamic Gate (`τ = 0.15`)** | 97.08% | 37.66% | 38.04% | **428.5s (`-20.1%` flat S2)** |
| **`test`** ($n=2,808$) | **WebExtract-RDM: Focused System-2** (S1 Prune → S2) | **97.15%** | **39.17%** | **39.51%** | **426.7s (`2.46×–4.08×` faster)** |

Full SFT training data provenance and `LeakageGuard` zero-overlap audit (`843` hosts / `8,990` URLs / `38,416` HTML SHA-256 digests) are documented in [`docs/SFT_DATA_PROVENANCE.md`](docs/SFT_DATA_PROVENANCE.md).

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/lexmount/webextract-rdm.git
cd webextract-rdm
pip install -e ".[demo]"
```

### 2. Serve Single-GPU (`TP=1`) System-1 + System-2 Engine
```bash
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
```

### 3. Launch Interactive Demo (with Decision Trace Inspector)
```bash
WE_VLLM_ENDPOINTS="http://127.0.0.1:18504" python demo/app.py
```

---

## Reproducing Official External Benchmarks

All evaluation scripts call unmodified upstream benchmark scorers and emit per-page JSONL records for 10,000-draw clustered bootstrap confidence intervals:

- **SWDE Official 8,000-Page Protocol (80 websites × 100 pages, AutoScraper / SIGIR'11 scorers)**:
  `python -m webextract.eval_swde_official_8000 --swde-raw-dir ./data/swde_raw --swde-gt-dir ./data/swde_gt --endpoints http://127.0.0.1:18504 --out-dir ./results/swde_8000`
- **Zyte (140 product pages, official upstream `ground-truth.json` & $2\times 2$ controlled ablation)**:
  `python -m webextract.eval_zyte140_2x2_ablation --zyte-root ./data/zyte --out-dir ./results/zyte140_2x2`
- **Same-Query Paired System-1 ↔ System-2 Gating (`ScrapeGraphAI-100k` `human_eval` & `test` + `audit_tools/paired_gate.py`)**:
  `python -m webextract.eval_paired_s1_s2_gate --parquet ./data/human_eval.parquet --mode paired_dual --endpoints http://127.0.0.1:18504 --out-dir ./results/paired_gate`
- **Zyte Articles (181 pages)**, **Expanded-SWDE (21 sites / 2,100 pages)**, **LiveWeb-IE (ICLR 2026, 15 sites / 342 queries)**, **NewsXLM (6 languages, 2,916 pages)** & **WebSRC Dev (913 pages / 52,826 QAs)**:
  See `webextract/eval_*_1to1.py`.

---

## Ethics, Provenance & License

Released under the [Apache-2.0 License](LICENSE). Third-party benchmark HTMLs remain subject to their respective upstream terms (e.g., `LiveWeb-IE` non-commercial academic license); this repository distributes only code, SFT provenance documentation (`docs/SFT_DATA_PROVENANCE.md`), SHA-256 verification tools (`audit_tools/`), and evaluation harnesses.
