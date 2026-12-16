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

# WebExtract-RDM

**WebExtract-RDM** is an open-weights, Apache-2.0 licensed dual-system model and modular inference framework for **schema-constrained structured web information extraction**. Built on a sparse Mixture-of-Experts backbone (`35B` total / `~3B` active parameters per token), it unifies a **post-hoc temperature-calibrated 1-token System-1 recursive decision head (`/v1/decide`)** and **same-backbone RDM-focused Guided-JSON System-2 generation (`/v1/chat/completions`)** inside a single vLLM engine.

- **Code Repository (Apache-2.0)**: [https://github.com/lexmount/webextract-rdm](https://github.com/lexmount/webextract-rdm)
- **Model Weights (Apache-2.0)**: [https://huggingface.co/Lexmount/WebExtract-RDM](https://huggingface.co/Lexmount/WebExtract-RDM)
- **Interactive Online Demo**: [https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo](https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo)

---

## 1. Standard Web Extraction & QA Benchmarks (Pure System-1 · `0` Generation Tokens)

On standard structured web extraction and structural reading comprehension benchmarks where target values reside verbatim in DOM nodes, HTML attributes, embedded JSON-LD, or 2D tables, **WebExtract-RDM** executes purely via **System-1 Recursive Decisions (`0` autoregressive generation calls)**:

| Official Public Benchmark | Scale & Protocol | Official Primary Metric | Base Backbone Direct | Strongest External Direct (`gpt-6-luna` / `deepseek-v4.1-flash`) | Best Open-Weights Decider (`JEV-27B` / `Wald-26B`) | **WebExtract-RDM (Ours)** |
|:--|:--|:--|--:|--:|--:|--:|
| **SWDE** | 8,000 pages (8 domains × 80 sites × first 100 pages) | AutoScraper Macro-F1 | 69.64% | 71.77% / 69.91% | 76.88% / 75.16% | **85.15%** |
| **Zyte** | 140 product pages (official `ground-truth.json`) | Full-Page Exact (Stock F1) | 57.14% (87.12%) | 44.29% / 55.00% | — (92.81% / 90.11%) | **67.86% (95.34%)** |
| **LiveWeb-IE** | 15 sites / 4,690 live pages / 342 queries | Query Macro-F1 | 29.49% | — | 40.88% / 41.45% | **54.15%** |
| **Expanded-SWDE** | 21 sites × 100 pages = 2,100 pages (297 attrs) | Site-Attribute Macro-F1 | 83.76% | — | 66.81% / 72.02% | **87.14%** |
| **NewsXLM** | 6 languages (`ar/de/en/ko/ru/zh`), 2,916 pages | 5-Attribute Macro-F1 | 56.45% | — | 61.28% / 60.18% | **70.18%** |
| **WebSRC Dev** | 20 unseen sites, 913 pages / 52,826 QAs | Exact Match (EM) | 87.16% | — | 80.00% / 80.03% | **87.43%** |
| **Zyte Articles** | 181 multi-domain news articles | Article Body Word-F1 | — | — | 93.29% / 92.21% | **96.19%** |

---

## 2. Complex Nested Schemas & RDM-Guided System-2 (`ScrapeGraphAI-100k`)

When user schemas contain **deeply nested `array_of_objects` (`$defs`)** or require **free-form sub-span synthesis** that cannot be satisfied by pure node selection, unconstrained direct LLM generation suffers from severe JSON Schema violations and full-page DOM noise.

**WebExtract-RDM** first uses **System-1 RDM** to prune unrelated DOM blocks (`>70%` context reduction), then uses a calibrated **`p_span` gate (`τ = 0.15`)** to keep verbatim flat queries in `System-1` while routing complex or prose-synthesis queries to **Focused System-2 Guided-JSON** over only the selected evidence blocks:

| Split & Scale | Method | Schema Compliance | Strict Schema-Valid Score | Loose Value Score | Mean Latency |
|:--|:--|--:|--:|--:|--:|
| **`human_eval`** ($n=100$, human verbatim GT) | `deepseek-v4.1-flash` (Equal-Evidence Direct) | 50.00% | 33.67% | 41.21% | 37.39s |
| **`human_eval`** ($n=100$) | `gpt-6-luna` (`reasoning='low'`, Equal-Evidence Direct) | 62.00% | 38.77% | 46.79% | 41.41s |
| **`human_eval`** ($n=100$) | Same-Backbone Full-Page Direct (+ Guided-JSON) | **99.00%** | 43.37% | 43.37% | 45.21s |
| **`human_eval`** ($n=100$) | **WebExtract-RDM: Focused System-2** (S1 Prune → S2) | 98.00% | 43.79% | 43.79% | **18.56s (`2.4×` faster)** |
| **`human_eval`** ($n=100$) | **WebExtract-RDM: `p_span` Dynamic Gate (`τ = 0.15`)** | 98.00% | **44.15%** | 44.15% | **18.78s (`2.4×` faster)** |
| **`test`** ($n=2,808$, frozen `τ = 0.15`) | `deepseek-v4.1-flash` (Equal-Evidence Direct) | 46.58% | 27.52% | 34.45% | 554.9s |
| **`test`** ($n=2,808$) | `gpt-6-luna` (`reasoning='low'`, Equal-Evidence Direct) | 62.64% | 31.51% | 38.37% | 1743.5s |
| **`test`** ($n=2,808$) | Same-Backbone Full-Page Direct (+ Guided-JSON) | 96.72% | 38.71% | 39.19% | 1050.4s |
| **`test`** ($n=2,808$) | **WebExtract-RDM: `p_span` Dynamic Gate (`τ = 0.15`)** | 97.08% | 37.66% | 38.04% | **428.5s (`-20.1%` flat S2 calls)** |
| **`test`** ($n=2,808$) | **WebExtract-RDM: Focused System-2** (S1 Prune → S2) | **97.15%** | **39.17%** | **39.51%** | **426.7s (`2.46×–4.08×` faster)** |

> **Note**: *Strict Schema-Valid Score* (`is_schema_compliant × value_score`) credits only outputs passing JSON Schema validation, reflecting typed production pipelines. Full SFT training data provenance and `LeakageGuard` zero-overlap audit (`843` hosts / `8,990` URLs / `38,416` HTML SHA-256 digests) are documented in [`docs/SFT_DATA_PROVENANCE.md`](https://github.com/lexmount/webextract-rdm/blob/main/docs/SFT_DATA_PROVENANCE.md).

---

## Architecture Overview

1. **Deterministic 4-Channel HTML/DOM Representation (`webextract/parser.py`)**:
   - **Channel 1**: Hierarchical semantic DOM blocks (`SemanticBlock`) and verbatim leaf text nodes (`TextCandidate`).
   - **Channel 2**: High-value HTML attributes (`@href`, `@src`, `@data-*`, `@content`, `@datetime`) with deterministic relative-to-absolute URL resolution.
   - **Channel 3**: Embedded structured metadata (`JSON-LD`, `Microdata`, `OpenGraph`, form inputs, and script key-value pairs).
   - **Channel 4**: Repeated structural path groups (`StructuralGroup`) and 2D table/card clusters.
2. **Calibrated System-1 Recursive Decision Model (RDM) + Exact $O(m^2)$ GFM Bayes Set Decoding**:
   - **Level 1 (Block/Container Focusing)**: Prunes cookie banners, navigation bars, and related-product carousels to focus on primary evidence blocks.
   - **Level 2 (Shared-Prefix Field & Set Decisions)**: Evaluates all schema fields over one byte-identical shared page state prefix. Multi-value list fields are decoded via exact $O(m^2)$ General F-Measure maximization (`gfm_decode_set`).
   - **Epistemic Separation**: Distinguishes scope misses (`EXPAND_SCOPE` backtracking to unselected blocks) from calibrated global emptiness (`ABSTAIN_NULL`).
3. **Dynamic `p_span` System-1 ↔ Focused System-2 Routing**:
   - Verbatim atomic/multi-value queries execute on **Pure System-1** (`0` autoregressive generation tokens); complex nested (`array_of_objects`) or high-`p_span` queries delegate exclusively the **RDM-focused blocks** to **System-2 Guided-JSON** on the same served checkpoint.

---

## Repository Contents & Calibrated Decision Head

| File | Description |
|:--|:--|
| `model-00001-of-00033.safetensors` .. `00033` | Merged BF16 weights (`33` shards, zero runtime LoRA overhead) |
| `decision_head.json` | 24-way linear verbalizer projection & logit bias vector (`Yes`/`No` + `A`..`P` choice slots) |
| `calibration.json` | Post-hoc NLL-calibrated temperatures (`T_noul = 1.152543`, `T_choice = 1.124308`) |
| `config.json`, `tokenizer*`, `processing_qwen4.py` | Tokenizer & model configuration |

---

## Quickstart: Single-GPU (`TP=1`) vLLM Deployment

Serve **both** System-1 (`/v1/decide`) and System-2 (`/v1/chat/completions`) from a single `A100-80GB` GPU:

```bash
git clone https://github.com/lexmount/webextract-rdm.git
cd webextract-rdm

MODEL_DIR="/path/to/WebExtract-RDM"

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
  --served-model-name WebExtract-RDM \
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
    client = DualSystemClient(["http://127.0.0.1:18504"], s2_model="WebExtract-RDM")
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
