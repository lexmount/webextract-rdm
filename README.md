# WebExtract-RDM: Calibrated Recursive Decision & Dual-System Web Extraction

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-WebExtract--RDM--Qwen4--35B--A3B-yellow)](https://huggingface.co/Lexmount/WebExtract-RDM-Qwen4-35B-A3B)
[![Interactive Demo](https://img.shields.io/badge/%F0%9F%95%B8%EF%B8%8F%20Demo-Gradio%20Space-blue)](https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo)

**WebExtract-RDM** is an open-source, Apache-2.0 licensed software resource, calibrated recursive decision model, and benchmark evaluation suite for **schema-constrained structured web information extraction**. Rather than passing raw HTML directly into unconstrained autoregressive decoding, WebExtract-RDM decomposes extraction into:

1. **Deterministic 4-Channel HTML/DOM Parsing (`webextract/parser.py`)**: Extracts semantic DOM blocks & verbatim leaf text nodes, resolved HTML attributes (`@href`, `@src`, `@data-*`), embedded structured metadata (`JSON-LD`, `Microdata`, `OpenGraph`, script KV), and repeated structural path groups / 2D tables in pure Python stdlib (~5–15 ms/page).
2. **Calibrated System-1 Recursive Decision Model (`webextract/rdm_extractor.py` + `webextract/set_decoder.py`)**: Executes single-forward-pass calibrated `/v1/decide` choices (`choice` / `noul`) over a shared page prefix, exact $O(m^2)$ GFM Bayes Set Decoding for multi-value lists, and epistemic separation between scope expansion (`EXPAND_SCOPE`) and null abstention (`ABSTAIN_NULL`).
3. **Dynamic `p_span` System-1 ↔ System-2 Routing**: Routes verbatim scalar/list extraction to pure System-1 (`0` autoregressive generation tokens) while delegating inner prose sub-spans, conditional filtering, and nested `array_of_objects` schemas to Focused System-2 Guided-JSON over the RDM-pruned blocks.
4. **Pluggable Decision Backend Arena (`webextract/eval_decider_arena.py`)**: Evaluates local vLLM checkpoints, open-weights decision models (`Wald-26B-A4B`, `JEV-27B`, `JEV-35B`), commercial decision APIs, and equal-evidence direct LLM baselines (`Base Qwen4-35B-A3B`, `deepseek-v4.1-flash`, `gpt-6-luna`) under identical 4-channel inputs and official upstream scorers.

---

## Key Evaluation Highlights (Official Upstream Protocols)

- **SWDE Official 8,000-Page Protocol** (`80 sites × 100 pages`, `320` site-attribute pairs): **`85.15%` AutoScraper Macro-F1** / **`88.50%` SIGIR'11 Page-Hit F1** with **`0` System-2 generation calls**, outperforming all three equal-evidence direct LLMs (`gpt-6-luna` `71.77%`, `deepseek-v4.1-flash` `69.91%`, `Base Qwen4-35B-A3B` `69.64%`) by **`+13.38` to `+15.52 pp`** across 8/8 domains and all three open-weights decision models (`autotrust/JEV-27B` `76.88%`, `org2ai/Wald-26B-A4B` `75.16%`, `autotrust/JEV-35B` `57.13%`) by **`+8.27` to `+28.02 pp`**.
- **Zyte Products Official 140 Pages** ($2 \times 2$ Controlled Ablation + 3 Equal-Evidence Direct LLMs): **`90.98%` Price F1 / `78.83%` SKU F1 / `95.34%` Availability F1 / `67.86%` Full-Page Exact Match** while cutting input tokens by **`47.1%`** vs. single-layer selection and outperforming `Base Qwen4` (`57.14%`), `deepseek-v4.1-flash` (`55.00%`), and `gpt-6-luna` (`44.29%`) on full-page exact match.
- **ScrapeGraphAI-100k Paired System-1 ↔ System-2 Gating** (`human_eval` $n=100$ & `test` $n=2,808$, frozen $\tau=0.15$): **`98.00%` Schema Compliance** and **`44.15%` Strict Schema-Valid Value Score** on `human_eval` (**`2.2×–2.4×` faster** than direct LLMs, beating `gpt-6-luna` `38.77%`, `deepseek-v4.1-flash` `33.67%`, and `Base Qwen4` `43.37%`), and **`39.17%` / `37.66%` Strict Schema-Valid Value Score** on `test` (`2.46×` faster, saving `20.1%` flat generation calls under `p_span` gating).
- **SFT Training Data Provenance & Zero-Leakage Audit**: Full per-source breakdown (`48,000` Branch-1 + `55,792` Branch-2A + `17,420` Branch-2B rows, `4,105` held-out calibration rows, `LeakageGuard` blocking `843` hosts / `8,990` URLs / `38,416` HTML SHA-256 digests) is documented in [`docs/SFT_DATA_PROVENANCE.md`](docs/SFT_DATA_PROVENANCE.md).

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
MODEL_DIR="/path/to/WebExtract-RDM-Qwen4-35B-A3B"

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
- **Zyte Products (140 pages, official upstream `ground-truth.json` & $2\times 2$ controlled ablation)**:
  `python -m webextract.eval_zyte140_2x2_ablation --zyte-root ./data/zyte --out-dir ./results/zyte140_2x2`
- **Same-Query Paired System-1 ↔ System-2 Gating (`ScrapeGraphAI-100k` `human_eval` & `test` + `audit_tools/paired_gate.py`)**:
  `python -m webextract.eval_paired_s1_s2_gate --parquet ./data/human_eval.parquet --mode paired_dual --endpoints http://127.0.0.1:18504 --out-dir ./results/paired_gate`
- **Zyte Articles (181 pages)**, **Expanded-SWDE (21 sites / 2,100 pages)**, **LiveWeb-IE (ICLR 2026, 15 sites / 342 queries)**, **NewsXLM (6 languages, 2,916 pages)** & **WebSRC Dev (913 pages / 52,826 QAs)**:
  See `webextract/eval_*_1to1.py`.

---

## Ethics, Provenance & License

Released under the [Apache-2.0 License](LICENSE). Third-party benchmark HTMLs remain subject to their respective upstream terms (e.g., `LiveWeb-IE` non-commercial academic license); this repository distributes only code, SFT provenance documentation (`docs/SFT_DATA_PROVENANCE.md`), SHA-256 verification tools (`audit_tools/`), and evaluation harnesses.
