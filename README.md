# WebExtract-Jev: Calibrated Recursive Decision & Dual-System Web Extraction

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-WebExtract--Jev--Qwen4--35B--A3B-yellow)](https://huggingface.co/Lexmount/WebExtract-Jev-Qwen4-35B-A3B)
[![Interactive Demo](https://img.shields.io/badge/%F0%9F%95%B8%EF%B8%8F%20Demo-Gradio%20Space-blue)](https://huggingface.co/spaces/Lexmount/WebExtract-Jev-Demo)

**WebExtract-Jev** is an open-source, Apache-2.0 licensed software resource and benchmark evaluation suite for **schema-constrained structured web information extraction**. Rather than passing raw HTML directly into autoregressive decoding, WebExtract-Jev decomposes extraction into:

1. **Deterministic 4-Channel HTML/DOM Parsing (`webextract/parser.py`)**: Extracts semantic DOM blocks & verbatim leaf text nodes, resolved HTML attributes (`@href`, `@src`, `@data-*`), embedded structured metadata (`JSON-LD`, `Microdata`, `OpenGraph`, script KV), and repeated structural path groups / 2D tables in pure Python stdlib (~5–15 ms/page).
2. **Calibrated System-1 Recursive Decision Model (`webextract/rdm_extractor.py` + `webextract/set_decoder.py`)**: Executes single-forward-pass calibrated `/v1/decide` choices (`choice` / `noul`) over a shared page prefix, exact $O(m^2)$ GFM Bayes Set Decoding for multi-value lists, and epistemic separation between scope expansion (`EXPAND_SCOPE`) and null abstention (`ABSTAIN_NULL`).
3. **Dynamic `p_span` System-1 ↔ System-2 Routing**: Routes verbatim scalar/list extraction to pure System-1 (`0` autoregressive generation tokens) while delegating inner prose sub-spans, conditional filtering, and nested `array_of_objects` schemas to Focused System-2 Guided-JSON over the RDM-pruned blocks.
4. **Pluggable Decision Backend Arena (`webextract/eval_decider_arena.py`)**: Evaluates local vLLM checkpoints, open-weights decision models (`Wald-26B-A4B`, `JEV-27B`, `JEV-35B`), commercial decision APIs, and equal-evidence direct LLM baselines under identical 4-channel inputs and official upstream scorers.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/lexmount/webextract-jev.git
cd webextract-jev
pip install -e ".[demo]"
```

### 2. Serve Single-GPU (`TP=1`) System-1 + System-2 Engine
```bash
MODEL_DIR="/path/to/WebExtract-Jev-Qwen4-35B-A3B"

docker run -d --init --name webextract-jev \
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
- **Zyte Articles (181 pages, Dragnet/Readability F1)**:
  `python -m webextract.eval_zyte_articles_1to1 --endpoints http://127.0.0.1:18504 --out-dir ./results/zyte_articles`
- **Expanded-SWDE (21 sites / 297 attributes / 2,100 pages)**:
  `python -m webextract.eval_expanded_swde_full_1to1 --endpoints http://127.0.0.1:18504 --out-dir ./results/expanded_swde`
- **LiveWeb-IE (ICLR 2026, 15 sites / 342 queries, Type I–IV)**:
  `python -m webextract.eval_liveweb_ie_full_1to1 --endpoints http://127.0.0.1:18504 --out-dir ./results/liveweb_ie`
- **NewsXLM (6 languages, 2,916 pages)** & **WebSRC Dev (913 pages / 52,826 QAs)**:
  `python -m webextract.eval_newsxlm_full_1to1 ...` / `python -m webextract.eval_websrc_full_1to1 ...`
- **Same-Query Paired System-1 ↔ System-2 Gating (`ScrapeGraphAI-100k` `human_eval` & `test` + `audit_tools/paired_gate.py`)**:
  `python -m webextract.eval_paired_s1_s2_gate --parquet ./data/human_eval.parquet --mode paired_dual --endpoints http://127.0.0.1:18504 --out-dir ./results/paired_gate`

---

## Ethics, Provenance & License

Released under the [Apache-2.0 License](LICENSE). Third-party benchmark HTMLs remain subject to their respective upstream terms (e.g., `LiveWeb-IE` non-commercial academic license); this repository distributes only code, SHA-256 verification tools (`audit_tools/`), and evaluation harnesses.
