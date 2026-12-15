---
title: WebExtract-Jev Interactive Demo
emoji: 🕸️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.12.0"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Calibrated Recursive Decision & System-1/System-2 Web IE
---

# WebExtract-Jev Interactive Demo

Interactive web extraction workbench for **WebExtract-Jev** (`Qwen4-35B-A3B` with calibrated `/v1/decide` linear decision head, Recursive Decision Model [RDM], Exact $O(m^2)$ GFM Bayes Set Decoding, and Dynamic `p_span` System-1 ↔ System-2 Routing).

## Features
- **Live Mode Switching**: Toggle in real time between:
  - `rdm_hybrid`: Level-1 DOM semantic block pruning + calibrated System-1 field/set decisions + dynamic `p_span` routing to Focused System-2 Guided-JSON when inner sub-span synthesis or conditional filtering is required.
  - `s2_fullpage`: Equal-Evidence 4-channel full-page autoregressive JSON generation baseline.
  - `compare_both`: Side-by-side execution on identical HTML & JSON Schema inputs.
- **Auditable Decision Trace**: Inspect the 4-channel deterministic DOM parse (`blocks`, `text_nodes`, `tables`, `JSON-LD/meta`, `HTML attributes`), Level-1 selected block IDs, unrounded `p_span` gate probability, per-field calibrated confidence, token telemetry, and wall-clock latency.
- **Built-In Safety & Rate Limiting**: Sliding-window per-IP (`10 req/min`) and global (`300 req/hour`) rate limits, strict HTML/Schema payload bounds, zero outbound URL fetching (SSRF-free), and zero credential/IP exposure.

## Running Locally

```bash
pip install -r demo/requirements.txt
WE_VLLM_ENDPOINTS="http://127.0.0.1:18504" python demo/app.py
```
