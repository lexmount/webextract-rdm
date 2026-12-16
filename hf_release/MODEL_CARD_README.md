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

<p align="left">
  <a href="https://github.com/lexmount/webextract-rdm"><img src="https://img.shields.io/badge/GitHub-Code_%26_Benchmarks-181717?logo=github" alt="GitHub"></a>
  <a href="https://huggingface.co/spaces/Lexmount/WebExtract-RDM-Demo"><img src="https://img.shields.io/badge/%F0%9F%95%B8%EF%B8%8F_Live_Demo-Hugging_Face_Space-2563eb" alt="Demo"></a>
  <a href="https://github.com/lexmount/webextract-rdm/blob/main/docs/SFT_DATA_PROVENANCE.md"><img src="https://img.shields.io/badge/Audit-SFT_Provenance_%26_Zero_Leakage-059669" alt="Provenance"></a>
  <img src="https://img.shields.io/badge/License-Apache_2.0-16a34a" alt="Apache-2.0">
</p>

**WebExtract-RDM** is an open-weights, dual-system model for **schema-constrained structured web information extraction**. Built on a sparse Mixture-of-Experts backbone (`35B` total / `~3B` active parameters per token), a single checkpoint simultaneously serves:
- **System-1 (`/v1/decide`)**: Temperature-calibrated 1-token recursive DOM selection + exact $O(m^2)$ GFM Bayes set decoding (`0` autoregressive generation tokens).
- **Focused System-2 (`/v1/chat/completions`)**: Constrained Guided-JSON generation **only over System-1 pruned evidence blocks**, triggered dynamically via a calibrated `p_span` gate (`τ = 0.15`) for nested schemas and sub-span prose synthesis.

![WebExtract-RDM Dual-System Architecture](assets/fig1_architecture.png)

---

## 1. Standard Web Extraction & QA (Pure System-1 · `0` Generation Tokens)

When target attributes already exist verbatim in DOM text nodes, HTML attributes (`@href`, `@src`, `@data-*`), embedded `JSON-LD`, or 2D tables, **WebExtract-RDM** executes via **100% Pure System-1 Recursive Decisions (`0` generation calls)**—outperforming equal-evidence Direct LLMs and specialized open/commercial decision models across standard public benchmarks:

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

When user schemas contain **deeply nested `array_of_objects` (`$defs`)** or require **free-form sub-span synthesis**, feeding full webpages directly to external LLMs causes severe **JSON Schema collapse** (`37%–53%` of outputs violate the target schema).

**WebExtract-RDM** first uses **System-1 RDM** to prune `>70%` unrelated DOM noise, then routes complex synthesis queries via the calibrated `p_span` gate (`τ = 0.15`) to **Focused System-2 Guided-JSON** over only the selected blocks:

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

> *Strict Schema-Valid Score* (`is_schema_valid × value_score`) credits only outputs passing JSON Schema validation, reflecting typed production pipelines. Full SFT data provenance and `LeakageGuard` zero-overlap audit (`843` hosts / `8,990` URLs / `38,416` HTML SHA-256 digests) are documented in [`docs/SFT_DATA_PROVENANCE.md`](https://github.com/lexmount/webextract-rdm/blob/main/docs/SFT_DATA_PROVENANCE.md).

---

## 3. Repository Contents

| Artifact | Description |
|:--|:--|
| `model-00001-of-00033.safetensors` .. `00033` | Static merged BF16 weights (`33` shards, zero runtime LoRA overhead) |
| `decision_head.json` | Position-debiased 24-way linear verbalizer (`Yes`/`No` + `A`..`P` slots) |
| `calibration.json` | Held-out NLL-calibrated temperatures (`T_noul = 1.152543`, `T_choice = 1.124308`) |
| `config.json`, `tokenizer*`, `processing_qwen4.py` | Tokenizer & model configuration |

---

## 4. Quickstart: Single-GPU (`TP=1`) vLLM Deployment

Serve **both** System-1 (`/v1/decide`) and System-2 (`/v1/chat/completions`) from a single `80GB` GPU:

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
  --served-model-name Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 18504 \
  --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 32768 --gpu-memory-utilization 0.93 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256 \
  --language-model-only --trust-remote-code \
  --logprobs-mode processed_logits --max-logprobs 24 \
  --trust-request-chat-template \
  --max-num-seqs 32 --max-num-batched-tokens 16384 --async-scheduling \
  --engram-config '{"cpu_offload": true}' \
  --prefix-cache-retention-interval 1088 \
  --enable-mamba-shared-prefix-checkpoint \
  --disable-flashinfer-autotune
```

### Python Extraction Call

```python
import asyncio
from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid

async def run():
    client = DualSystemClient(["http://127.0.0.1:18504"])
    html = """
    <html><body>
      <main class="product-detail">
        <h1>Logitech MX Master 3S Wireless Mouse</h1>
        <span class="price">$99.99</span>
        <meta itemprop="sku" content="910-006556" />
        <div class="stock">In Stock</div>
      </main>
    </body></html>
    """
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "price": {"type": "string"},
            "sku": {"type": ["string", "null"]},
            "availability": {"type": "string", "enum": ["InStock", "OutOfStock"]},
        },
        "required": ["name", "price", "sku", "availability"],
    }
    result, trace = await extract_rdm_hybrid(client, "demo_1", html, "https://shop.example/mx3s", schema)
    print("Extracted JSON:", result)
    await client.close()

asyncio.run(run())
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
