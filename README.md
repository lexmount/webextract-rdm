# WebExtract-RDM: Calibrated Recursive Decision & Dual-System Web Extraction

<p align="left">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-16a34a" alt="License"></a>
  <a href="https://huggingface.co/Lexmount/WebExtract-RDM"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-WebExtract--RDM-f59e0b" alt="Model"></a>
  <a href="https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo"><img src="https://img.shields.io/badge/%F0%9F%95%B8%EF%B8%8F_Live_Demo-Gradio_Space-2563eb" alt="Demo"></a>
  <a href="docs/SFT_DATA_PROVENANCE.md"><img src="https://img.shields.io/badge/Audit-SFT_Provenance_%26_Zero_Leakage-059669" alt="Provenance"></a>
</p>

**WebExtract-RDM** is an open-source, Apache-2.0 licensed software resource, calibrated recursive decision model (`35B` total / `~3B` active sparse MoE), and benchmark evaluation suite for **schema-constrained structured web information extraction**.

![WebExtract-RDM Dual-System Architecture](assets/fig1_architecture.png)

---

## 1. Standard Web Extraction & QA (Pure System-1 · `0` Generation Tokens)

On standard structured web extraction and structural reading comprehension benchmarks where target values exist verbatim in DOM nodes, HTML attributes (`@href`, `@src`), `JSON-LD`, or 2D tables, **WebExtract-RDM** executes purely via **System-1 Recursive Decisions (`0` autoregressive generation calls)**:

![Pillar 1: Standard Web Extraction & QA Benchmarks](assets/fig2_pillar1_standard_benchmarks.png)

| Benchmark | Official Scale & Metric | Base Direct | `deepseek-v4.1-flash` Direct | `gpt-6-luna` Direct | Best Open Decider (`JEV-27B`) | Best Commercial Decider (`pplx-v1.2`) | **WebExtract-RDM (Ours)** |
|:--|:--|--:|--:|--:|--:|--:|--:|
| **SWDE** | 8,000 pages · AutoScraper F1 | 69.64% | 69.91% | 71.77% | 76.88% | 83.60% | **85.15%** |
| **Zyte** | 140 product pages · 3-Field F1 (Page Exact) | 84.05% (57.1%) | 82.75% (55.0%) | 78.62% (44.3%) | 84.59% | 86.47% | **88.38% (67.9%)** |
| **LiveWeb-IE** | 15 live sites / 342 queries · Macro-F1 | 29.49% | 36.31% | *running* | 40.88% | 45.87% | **54.15%** |
| **Expanded-SWDE** | 2,100 pages / 297 attrs · Macro-F1 | 83.76% | 67.34% | 80.70% | 66.81% | 76.82% | **87.14%** |
| **NewsXLM** | 6 languages / 2,916 pages · 5-Attr F1 | 56.45% | 50.43% | *running* | 61.28% | 67.90% | **70.18%** |
| **WebSRC Dev** | 20 unseen sites / 52,826 QAs · EM | 87.16% | 80.94% | **89.19%** | 80.00% | 80.25% | 87.43% |

---

## 2. Complex Nested Schemas: Why RDM-Guided System-2 Beats Direct LLMs (`ScrapeGraphAI-100k`)

When user schemas contain **deeply nested `array_of_objects` (`$defs`)** or require **free-form sub-span synthesis**, unconstrained external LLM generation suffers from `37%–53%` JSON Schema violations. **WebExtract-RDM** first prunes `>70%` unrelated DOM blocks via System-1 RDM, then routes complex synthesis queries via the calibrated `p_span` gate (`τ = 0.15`) to **Focused System-2 Guided-JSON** over only the selected blocks:

![Pillar 2: ScrapeGraphAI-100k RDM-Guided System-2 vs Direct LLMs](assets/fig3_pillar2_scrapegraph_s2.png)

| Split | Method | Schema Compliance | Strict Schema-Valid Score | Loose Value Score |
|:--|:--|--:|--:|--:|
| **`human_eval`** ($n=100$) | `deepseek-v4.1-flash` (Equal-Evidence Direct) | 50.00% | 33.67% | 41.21% |
| **`human_eval`** ($n=100$) | `gpt-6-luna` (`reasoning='low'`, Equal-Evidence Direct) | 62.00% | 38.77% | 46.79% |
| **`human_eval`** ($n=100$) | Same-Backbone Full-Page Direct (+ Guided-JSON) | **99.00%** | 43.37% | 43.37% |
| **`human_eval`** ($n=100$) | **WebExtract-RDM: Focused System-2** (S1 Prune → S2) | 98.00% | 43.79% | 43.79% |
| **`human_eval`** ($n=100$) | **WebExtract-RDM: `p_span` Dynamic Gate (`τ = 0.15`)** | 98.00% | **44.15%** | 44.15% |
| **`test`** ($n=2,808$) | `deepseek-v4.1-flash` (Equal-Evidence Direct) | 46.58% | 27.52% | 34.45% |
| **`test`** ($n=2,808$) | `gpt-6-luna` (`reasoning='low'`, Equal-Evidence Direct) | 62.64% | 31.51% | 38.37% |
| **`test`** ($n=2,808$) | Same-Backbone Full-Page Direct (+ Guided-JSON) | 96.72% | 38.71% | 39.19% |
| **`test`** ($n=2,808$) | **WebExtract-RDM: `p_span` Dynamic Gate (`τ = 0.15`)** | 97.08% | 37.66% | 38.04% |
| **`test`** ($n=2,808$) | **WebExtract-RDM: Focused System-2** (S1 Prune → S2) | **97.15%** | **39.17%** | **39.51%** |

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
- **Expanded-SWDE (21 sites / 2,100 pages)**, **LiveWeb-IE (ICLR 2026, 15 sites / 342 queries)**, **NewsXLM (6 languages, 2,916 pages)** & **WebSRC Dev (913 pages / 52,826 QAs)**:
  See `webextract/eval_*_1to1.py`.

---

## Ethics, Provenance & License

Released under the [Apache-2.0 License](LICENSE). Third-party benchmark HTMLs remain subject to their respective upstream terms (e.g., `LiveWeb-IE` non-commercial academic license); this repository distributes only code, SFT provenance documentation (`docs/SFT_DATA_PROVENANCE.md`), SHA-256 verification tools (`audit_tools/`), and evaluation harnesses.
