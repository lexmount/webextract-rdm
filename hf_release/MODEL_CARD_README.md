---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: finetune
library_name: vllm
pipeline_tag: text-generation
language:
  - en
  - zh
  - de
  - ru
  - ko
  - ar
tags:
  - web-extraction
  - structured-output
  - recursive-decision-model
  - system-1
  - system-2
  - calibrated-decisions
  - mixture-of-experts
  - json-schema
---

# WebExtract-RDM (`Qwen4-35B-A3B`)

**WebExtract-RDM** is an open-weights, Apache-2.0 licensed dual-system model and modular inference framework for **schema-constrained structured web information extraction**. Built on the sparse Mixture-of-Experts (`Qwen4-35B-A3B`, 35B total / 3B active parameters per token) hybrid Gated-DeltaNet + Attention architecture, it pairs a **post-hoc temperature-calibrated 1-token System-1 decision head (`/v1/decide`)** with **same-backbone Guided-JSON System-2 generation (`/v1/chat/completions`)** inside a single vLLM engine.

- **Code Repository (Apache-2.0)**: [https://github.com/lexmount/webextract-rdm](https://github.com/lexmount/webextract-rdm)
- **Interactive Online Demo**: [https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo](https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo)

---

## Official External Benchmark Highlights

| Benchmark & Official Protocol | WebExtract-RDM (Ours) | Equal-Evidence Direct LLMs (`gpt-6-luna` / `deepseek-v4.1-flash` / `Base Qwen4`) | Open-Weights Decision Models (`JEV-27B` / `Wald-26B-A4B` / `JEV-35B`) |
|:--|:--:|:--:|:--:|
| **SWDE Official 8,000 Pages** (80 sites × 100 pages, AutoScraper 320 / SIGIR'11 Page-Hit) | **`85.15%` / `88.50%`** (`0` S2 calls) | `71.77%` / `69.91%` / `69.64%` (AutoScraper) | `76.88%` / `75.16%` / `57.13%` (AutoScraper) |
| **Zyte Products Official 140 Pages** (Price / SKU / Availability F1 · Full-Page Exact) | **`90.98 / 78.83 / 95.34%` · `67.86%`** | `44.29%` / `55.00%` / `57.14%` (Full-Page Exact) | `91.32/69.63/92.81%` (`JEV-27B`) · `90.30/77.49/90.11%` (`Wald-26B`) |
| **ScrapeGraphAI-100k `human_eval`** ($n=100$, Schema Compliance · Strict Valid Value) | **`98.00%` · `44.15%`** (`18.78s`, `p_span` gate) | `62.0% · 38.77%` / `50.0% · 33.67%` / `99.0% · 43.37%` (`37–45s`) | — |
| **ScrapeGraphAI-100k `test`** ($n=2,808$, Schema Compliance · Strict Valid Value) | **`97.15%` · `39.17%`** (Focused S2, `4.08×` faster) | `62.6% · 31.51%` / `46.6% · 27.52%` / `96.7% · 38.71%` | — |

Full SFT training data provenance (`48,000` Branch-1 + `55,792` Branch-2A + `17,420` Branch-2B samples, `4,105` held-out calibration rows, and `LeakageGuard` zero-overlap audit across `843` hosts / `8,990` URLs / `38,416` HTML SHA-256 digests) is documented in [`docs/SFT_DATA_PROVENANCE.md`](https://github.com/lexmount/webextract-rdm/blob/main/docs/SFT_DATA_PROVENANCE.md).

---

## Architecture Overview

Direct full-page LLM generation over raw HTML suffers from heavy token consumption, value paraphrasing, and schema/link hallucination. **WebExtract-RDM** decomposes web extraction into three auditable stages:

1. **Deterministic 4-Channel HTML/DOM Representation (`webextract/parser.py`)**:
   - **Channel 1**: Hierarchical semantic DOM blocks (`SemanticBlock`) and verbatim leaf text nodes (`TextCandidate`).
   - **Channel 2**: High-value HTML attributes (`@href`, `@src`, `@data-*`, `@content`, `@datetime`) with deterministic relative-to-absolute URL resolution.
   - **Channel 3**: Embedded structured metadata (`JSON-LD`, `Microdata`, `OpenGraph`, form inputs, and script key-value pairs).
   - **Channel 4**: Repeated structural path groups (`StructuralGroup`) and 2D table/card clusters.
2. **Calibrated System-1 Recursive Decision Model (RDM) + Exact $O(m^2)$ GFM Bayes Set Decoding**:
   - **Level 1 (Block/Container Focusing)**: Prunes cookie banners, navigation bars, and related-product carousels to focus on primary evidence blocks.
   - **Level 2 (Shared-Prefix Field & Set Decisions)**: Evaluates all schema fields over one byte-identical shared page state prefix (maximizing Mamba+Attention SHA-256 prefix cache hits). Multi-value list fields are decoded via exact $O(m^2)$ General F-Measure maximization (`gfm_decode_set`) rather than heuristic fixed thresholds.
   - **Epistemic Separation**: Distinguishes scope misses (`EXPAND_SCOPE` backtracking to unselected blocks) from calibrated global emptiness (`ABSTAIN_NULL`).
3. **Dynamic `p_span` System-1 ↔ System-2 Routing**:
   - A calibrated System-1 binary decision (`kind="noul"`) estimates `p_span`, the probability that satisfying the schema/query requires sub-span synthesis inside prose, format normalization, or multi-condition filtering rather than verbatim DOM node selection.
   - Verbatim atomic/multi-value queries execute on **Pure System-1** (`0` autoregressive generation tokens); complex nested (`array_of_objects`) or high-`p_span` queries delegate exclusively the **RDM-focused blocks** to **System-2 Guided-JSON** on the same served checkpoint.

---

## Repository Contents & Calibrated Decision Head

This repository distributes **merged `bfloat16` weights** (`33` safetensors shards, zero runtime LoRA overhead) together with the calibrated decision head artifacts:

| File | Description |
|:--|:--|
| `model-00001-of-00033.safetensors` .. `00033` | Merged BF16 backbone + supervised recursive decision weights |
| `decision_head.json` | 24-way linear verbalizer projection & logit bias vector (`Yes`/`No` + `A`..`P` choice slots) |
| `calibration.json` | Post-hoc NLL-calibrated temperatures (`T_noul = 1.152543`, `T_choice = 1.124308`) |
| `config.json`, `tokenizer*`, `processing_qwen4.py` | Tokenizer & model configuration |

---

## Quickstart: Single-GPU (`TP=1`) vLLM Deployment

Serve **both** System-1 (`/v1/decide`) and System-2 (`/v1/chat/completions`) from a single `A100-80GB` GPU:

```bash
git clone https://github.com/lexmount/webextract-rdm.git
cd webextract-rdm

MODEL_DIR="/path/to/WebExtract-RDM-Qwen4-35B-A3B"

docker run -d --init \
  --name webextract-rdm \
  --gpus '"device=0"' --network host --ipc host \
  -v "$(pwd):/workspace" \
  -v "$MODEL_DIR:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e JEV_DECIDE_HEAD_DIR=/model \
  --entrypoint python3 vllm/vllm-openai:qwen4 \
  /workspace/webextract/serve_decide_qwen4.py \
  --model /model \
  --served-model-name Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 18504 \
  --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 32768 --gpu-memory-utilization 0.93 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256 \
  --language-model-only --trust-remote-code \
  --logprobs-mode processed_logits --max-logprobs 24 \
  --trust-request-chat-template \
  --max-num-seqs 32 --max-num-batched-tokens 16384 \
  --async-scheduling \
  --engram-config '{"cpu_offload": true}' \
  --prefix-cache-retention-interval 1088 \
  --enable-mamba-shared-prefix-checkpoint \
  --disable-flashinfer-autotune
```

### Python Extraction Example

```python
import asyncio
from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid

SCHEMA = {
    "type": "object",
    "properties": {
        "price": {"type": ["number", "null"], "description": "Current selling price"},
        "sku": {"type": ["string", "null"], "description": "Primary product SKU"},
        "availability": {"enum": ["InStock", "OutOfStock", None]},
    },
    "required": ["price", "sku", "availability"],
}

async def main():
    client = DualSystemClient(["http://127.0.0.1:18504"], s2_model="Qwen/Qwen4-35B-A3B")
    html = open("product.html", encoding="utf-8").read()
    data, trace = await extract_rdm_hybrid(client, "page_1", html, "https://shop.example/item", SCHEMA)
    print("Extracted JSON:", data)
    print("Decision Trace:", trace)
    await client.close()

asyncio.run(main())
```

---

## Ethical Considerations & License

- **License**: Released under the **Apache License 2.0**.
- **Responsible Web Extraction**: WebExtract-RDM operates strictly on caller-supplied HTML documents and does not bypass robots.txt, paywalls, authentication gates, or anti-bot challenges. Benchmark reproductions distribute SHA-256 verification digests and official upstream loaders rather than redistributing copyrighted third-party web archives.
