"""WebExtract-RDM Public Interactive Demo (WWW Resource Track Artifact).

Features:
  - Live switching between `rdm_hybrid` (System-1 RDM + p_span System-1<->System-2 Gate),
    `s2_fullpage` (Equal-Evidence Full-Page Direct Generation), and `compare_both` (Side-by-Side).
  - Full Recursive Decision Trace visualization (4-channel DOM blocks/tables/JSON-LD/attributes,
    Level-1 block pruning, p_span routing probability, per-field calibrated confidence & GFM set trace).
  - Strict rate limiting (per-IP & global sliding window), payload caps, and zero SSRF / zero secret exposure.
"""
from __future__ import annotations

from collections import deque
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from webextract.client import DualSystemClient
from webextract.parser import parse_html
from webextract.rdm_extractor import extract_rdm_hybrid, extract_s2_fullpage

# ---------------------------------------------------------------------------
# Security & Rate-Limiting Configuration (Zero hardcoded IPs or credentials)
# ---------------------------------------------------------------------------

MAX_HTML_CHARS = int(os.environ.get("DEMO_MAX_HTML_CHARS", "250000"))
MAX_SCHEMA_CHARS = int(os.environ.get("DEMO_MAX_SCHEMA_CHARS", "16384"))
PER_IP_RPM = int(os.environ.get("DEMO_PER_IP_RPM", "10"))
GLOBAL_RPH = int(os.environ.get("DEMO_GLOBAL_RPH", "300"))

# Supports either direct vLLM `/v1/decide` endpoint(s) (`WE_VLLM_ENDPOINTS`)
# or authenticated WebExtract gateway (`WE_GATEWAY_URL` + `WE_GATEWAY_TOKEN`).
VLLM_ENDPOINTS = [x.strip() for x in os.environ.get("WE_VLLM_ENDPOINTS", "").split(",") if x.strip()]
GATEWAY_URL = os.environ.get("WE_GATEWAY_URL", "").strip().rstrip("/")
GATEWAY_TOKEN = os.environ.get("WE_GATEWAY_TOKEN", "").strip()
SERVED_MODEL = os.environ.get("WE_SERVED_MODEL", "Qwen/Qwen4-35B-A3B").strip()

_RATE_LOCK = threading.Lock()
_IP_HITS: dict[str, deque[float]] = {}
_GLOBAL_HITS: deque[float] = deque()


def _check_rate_limit(client_ip: str) -> str | None:
    now = time.time()
    with _RATE_LOCK:
        while _GLOBAL_HITS and now - _GLOBAL_HITS[0] > 3600.0:
            _GLOBAL_HITS.popleft()
        if len(_GLOBAL_HITS) >= GLOBAL_RPH:
            return f"Global demo quota reached ({GLOBAL_RPH} req/hour). Please retry in a few minutes."
        dq = _IP_HITS.setdefault(client_ip, deque())
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= PER_IP_RPM:
            return f"Rate limit exceeded ({PER_IP_RPM} req/min per client). Please wait ~30 seconds."
        dq.append(now)
        _GLOBAL_HITS.append(now)
    return None


# ---------------------------------------------------------------------------
# Built-In Real HTML + JSON Schema Examples
# ---------------------------------------------------------------------------

EXAMPLES: list[dict[str, str]] = [
    {
        "title": "1. E-Commerce Product (Price / SKU / Availability — Pure System-1)",
        "url": "https://shop.example.org/products/ergonomic-mech-keyboard-k8",
        "query": "",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "price": {"type": ["number", "null"], "description": "Current selling price of the main product"},
                    "sku": {"type": ["string", "null"], "description": "Primary product SKU / item code"},
                    "availability": {
                        "enum": ["InStock", "OutOfStock", None],
                        "description": "Stock availability of the main product",
                    },
                },
                "required": ["price", "sku", "availability"],
            },
            indent=2,
        ),
        "html": """<!DOCTYPE html>
<html lang="en">
<head>
  <title>KeyCraft K8 Pro Wireless Mechanical Keyboard | Official Store</title>
  <script type="application/ld+json">
  {"@context":"https://schema.org","@type":"Product","name":"KeyCraft K8 Pro","sku":"KC-K8PRO-RGB-BRN","offers":{"@type":"Offer","price":"119.00","priceCurrency":"USD","availability":"https://schema.org/InStock"}}
  </script>
</head>
<body>
  <div class="cookie-banner">We use cookies to improve your browsing experience. <button>Accept</button></div>
  <nav class="site-header"><a href="/">Home</a> <a href="/keyboards">Keyboards</a></nav>
  <main class="product-detail">
    <h1>KeyCraft K8 Pro QMK/VIA Wireless Mechanical Keyboard</h1>
    <p class="sku-line">Product Code: <span>KC-K8PRO-RGB-BRN</span></p>
    <div class="pricing">
      <del class="was-price">$149.00</del>
      <span class="sale-price" data-final-price="119.00">$119.00</span>
      <span class="shipping-note">+$8.50 flat-rate shipping</span>
    </div>
    <button class="buy-btn" data-availability="InStock">Add to Cart — Ships Today</button>
  </main>
  <aside class="related-products">
    <h2>Customers Also Viewed</h2>
    <div class="card"><span>Wrist Rest Pad</span> <span>$24.00</span> <span>SKU: KC-WRIST-01</span></div>
  </aside>
</body>
</html>""",
    },
    {
        "title": "2. Research Directory (Multi-Value Array + @href URLs — System-1 + GFM Set Decoding)",
        "url": "https://cs.university.edu/ai-lab/faculty",
        "query": "",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "lab_name": {"type": "string", "description": "Name of the research lab"},
                    "faculty_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "All core faculty member names listed in the lab directory",
                    },
                    "profile_urls": {
                        "type": "array",
                        "items": {"type": "string", "format": "uri"},
                        "description": "Full profile page URLs of the core faculty members",
                    },
                },
                "required": ["lab_name", "faculty_names", "profile_urls"],
            },
            indent=2,
        ),
        "html": """<!DOCTYPE html>
<html>
<head><title>Structured Intelligence Lab — Core Faculty</title></head>
<body>
  <header class="navbar"><a href="/about">About</a> | <a href="/admissions">Admissions</a></header>
  <section id="lab-main">
    <h1>Structured Intelligence & Web Systems Lab</h1>
    <p>Exploring calibrated decision models and verifiable web extraction.</p>
    <ul class="faculty-list">
      <li class="faculty-card"><a href="/people/elena-vance">Prof. Elena Vance</a> — Director, Machine Learning</li>
      <li class="faculty-card"><a href="/people/marcus-chen">Prof. Marcus Chen</a> — Natural Language Processing</li>
      <li class="faculty-card"><a href="/people/priya-nair">Prof. Priya Nair</a> — Web Data Management</li>
    </ul>
  </section>
  <footer class="site-footer"><a href="/privacy">Privacy Policy</a></footer>
</body>
</html>""",
    },
    {
        "title": "3. Prose Sub-Span & Conditional Filtering (Dynamic p_span Routes to Focused System-2)",
        "url": "https://docs.cloudbench.org/releases/2026-q4",
        "query": "Extract ONLY the benchmark configurations where P95 latency is strictly below 40 ms, and extract the exact cache hit ratio percentage number from the release prose.",
        "schema": json.dumps(
            {
                "type": "object",
                "properties": {
                    "shared_prefix_cache_hit_pct": {
                        "type": "number",
                        "description": "Exact shared prefix cache hit percentage reported in the release summary paragraph",
                    },
                    "low_latency_configs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Configuration names whose P95 latency is strictly below 40 ms",
                    },
                },
                "required": ["shared_prefix_cache_hit_pct", "low_latency_configs"],
            },
            indent=2,
        ),
        "html": """<!DOCTYPE html>
<html>
<head><title>CloudBench Runtime Release Notes</title></head>
<body>
  <nav class="topbar"><a href="/docs">Docs</a> <a href="/pricing">Pricing</a></nav>
  <article>
    <h1>Runtime Serving Release Notes</h1>
    <p>Under multi-field shared-page traffic, Mamba+Attention prefix checkpointing achieved an average
       prefix cache hit rate of 93.4 percent across production workloads while reducing host memory pressure.</p>
    <table>
      <thead><tr><th>Configuration</th><th>Throughput (req/s)</th><th>P95 Latency (ms)</th></tr></thead>
      <tbody>
        <tr><td>TP1-Merged-BF16</td><td>42.8</td><td>28.5</td></tr>
        <tr><td>TP1-PrefixCached</td><td>51.2</td><td>22.1</td></tr>
        <tr><td>TP2-Unmerged-Adapter</td><td>31.0</td><td>54.7</td></tr>
        <tr><td>FullPage-Autoregressive</td><td>7.4</td><td>312.0</td></tr>
      </tbody>
    </table>
  </article>
</body>
</html>""",
    },
]


def format_parser_preview(raw_html: str, url: str) -> dict[str, Any]:
    page = parse_html(raw_html, url or "https://example.org/")
    return {
        "title": page.title,
        "blocks_total": len(page.blocks),
        "leaf_text_nodes": len(page.text_nodes),
        "tables_total": len(page.tables),
        "structured_meta_kv": len(page.meta_nodes),
        "html_attributes": len(page.attr_nodes),
        "structural_groups": len(page.groups),
        "sample_blocks": [
            {"bid": b.bid, "tag": b.tag, "heading": (b.heading or "")[:60], "chars": len(b.text or ""), "noise": sorted(b.noise_tags or [])}
            for b in page.blocks[:10]
        ],
        "sample_meta": [
            {"source": m.source, "key": m.key, "value": str(m.value or "")[:100]}
            for m in page.meta_nodes[:10]
        ],
        "sample_attributes": [
            {"tag": a.tag, "attr": a.attr, "raw": str(a.value or "")[:80], "resolved": (a.resolved_url or "")[:100]}
            for a in page.attr_nodes[:10]
        ],
    }


async def _call_gateway(mode: str, html_text: str, url: str, schema_obj: dict[str, Any], query: str, tau: float) -> tuple[Any, dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if GATEWAY_TOKEN:
        headers["Authorization"] = f"Bearer {GATEWAY_TOKEN}"
    payload = {
        "html": html_text,
        "url": url or "https://demo.webextract.org/page",
        "schema": schema_obj,
        "query": query or "",
        "mode": mode,
        "span_gate_threshold": tau,
    }
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0), verify=False, trust_env=False) as hc:
        resp = await hc.post(f"{GATEWAY_URL}/extract/webextract_jev", headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Backend HTTP {resp.status_code}")
        body = resp.json()
    dt = round(time.perf_counter() - t0, 3)
    if not body.get("success", False):
        raise RuntimeError(str(body.get("error") or "Extraction failed")[:240])
    tr = dict(body.get("trace") or {"mode": mode})
    tr.pop("runtime", None)
    tr["elapsed_seconds"] = body.get("elapsed_seconds", dt)
    return body.get("data"), tr, dt


async def _call_vllm_direct(mode: str, html_text: str, url: str, schema_obj: dict[str, Any], query: str, tau: float) -> tuple[Any, dict[str, Any], float]:
    client = DualSystemClient(VLLM_ENDPOINTS, s2_model=SERVED_MODEL, max_inflight_per_endpoint=16, timeout=90.0)
    t0 = time.perf_counter()
    try:
        if mode == "s2_fullpage":
            data = await extract_s2_fullpage(
                client,
                "demo_req",
                html_text,
                url or "https://demo.webextract.org/page",
                schema_obj,
                query=query or "",
                max_chars=38000,
                max_tokens=2048,
                include_attrs=True,
            )
            tr: dict[str, Any] = {"mode": "s2_fullpage_equal_evidence", "route_summary": "Full-Page Autoregressive System-2"}
        else:
            data, tr = await extract_rdm_hybrid(
                client,
                "demo_req",
                html_text,
                url or "https://demo.webextract.org/page",
                schema_obj,
                query=query or "",
                allow_s2_span=True,
                s1_thinking="off",
                unlock_flat_span_gate=True,
                span_gate_threshold=tau,
            )
        dt = round(time.perf_counter() - t0, 3)
        tr["usage"] = client.summary()
        tr.get("usage", {}).pop("per_endpoint_calls", None)
        tr["elapsed_seconds"] = dt
        return data, tr, dt
    finally:
        await client.close()


def _summarize_trace_markdown(trace: dict[str, Any], elapsed_s: float) -> str:
    mode = trace.get("mode", "rdm_hybrid")
    if mode.startswith("s2_fullpage"):
        u = trace.get("usage") or {}
        return (
            f"### Execution Summary (`s2_fullpage` — Equal-Evidence Direct Generation)\n"
            f"- **Active Path**: Full-Page Autoregressive System-2 (`temperature=0.0`)\n"
            f"- **Wall-Clock Latency**: `{elapsed_s:.3f} s`\n"
            f"- **System-1 Calls**: `0` | **System-2 Calls**: `{u.get('s2_calls', 1)}`\n"
            f"- **Tokens**: prompt `{u.get('s2_prompt_tokens', 'N/A')}`, completion `{u.get('s2_completion_tokens', 'N/A')}`"
        )
    routed_s2 = bool(trace.get("routed_to_s2_short_block") or trace.get("complex_containers_selected"))
    p_span = trace.get("p_span_raw", trace.get("p_needs_s2_span"))
    sel_bids = trace.get("selected_bids") or trace.get("complex_containers_selected") or []
    u = trace.get("usage") or {}
    path_badge = (
        "Focused System-2 Guided-JSON (over RDM-pruned blocks)"
        if routed_s2
        else "Pure System-1 Recursive Decision + GFM Bayes Set Decoding (`0` System-2 generative tokens)"
    )
    lines = [
        "### Recursive Decision Trace (`rdm_hybrid`)",
        f"- **Active Route**: **{path_badge}**",
        f"- **Wall-Clock Latency**: `{elapsed_s:.3f} s`",
        f"- **Level-1 DOM Pruning**: Selected `{len(sel_bids)}` / `{trace.get('blocks_total', '?')}` blocks (`{sel_bids}`)",
    ]
    if p_span is not None:
        lines.append(f"- **System-1 ↔ System-2 Gate (`p_span`)**: `{float(p_span):.4f}`")
    if u:
        lines.append(
            f"- **Call & Token Telemetry**: S1 calls `{u.get('s1_calls', 0)}` (`{u.get('s1_prompt_tokens', 0)}` prompt toks) | "
            f"S2 calls `{u.get('s2_calls', 0)}` (`{u.get('s2_completion_tokens', 0)}` completion toks)"
        )
    fields = trace.get("fields") or {}
    if fields:
        lines.append("\n| Field | Decision Type | Calibrated Confidence | Summary |")
        lines.append("|:--|:--|--:|:--|")
        for fn, ft in fields.items():
            lines.append(f"| `{fn}` | `{ft.get('type', '-')}` | `{ft.get('conf', '-')}` | `{str(ft.get('choice', ft.get('count', '')))[:60]}` |")
    return "\n".join(lines)


async def run_extraction(
    html_text: str,
    url: str,
    schema_text: str,
    query: str,
    mode_choice: str,
    tau: float,
    request: gr.Request,
) -> tuple[str, str, str, str]:
    client_ip = (request.client.host if (request and request.client) else "local")
    rl_err = _check_rate_limit(client_ip)
    if rl_err:
        err_j = json.dumps({"error": rl_err}, indent=2, ensure_ascii=False)
        return err_j, "", f"**Rate Limited**: {rl_err}", "{}"

    if not html_text or not html_text.strip():
        return json.dumps({"error": "Please provide non-empty HTML content."}, indent=2), "", "Missing HTML.", "{}"
    if len(html_text) > MAX_HTML_CHARS:
        return json.dumps({"error": f"HTML exceeds demo limit ({MAX_HTML_CHARS} chars)."}, indent=2), "", "Input too large.", "{}"
    if len(schema_text or "") > MAX_SCHEMA_CHARS:
        return json.dumps({"error": f"Schema exceeds demo limit ({MAX_SCHEMA_CHARS} chars)."}, indent=2), "", "Schema too large.", "{}"

    try:
        schema_obj = json.loads(schema_text)
        if not isinstance(schema_obj, dict):
            raise ValueError("JSON Schema root must be a JSON object.")
    except Exception as exc:
        return json.dumps({"error": f"Invalid JSON Schema: {exc}"}, indent=2), "", "Schema parse error.", "{}"

    try:
        parser_diag = json.dumps(format_parser_preview(html_text, url), indent=2, ensure_ascii=False)
    except Exception as exc:
        parser_diag = json.dumps({"parser_preview_error": str(exc)[:300]}, indent=2, ensure_ascii=False)

    if not VLLM_ENDPOINTS and not GATEWAY_URL:
        msg = (
            "### Offline Parser Mode (No Live GPU Backend Configured)\n"
            "Set `WE_VLLM_ENDPOINTS` or `WE_GATEWAY_URL` to enable live neural System-1 / System-2 inference. "
            "The 4-channel deterministic DOM parser diagnostics are shown on the right."
        )
        return json.dumps({"notice": "Offline parser preview only"}, indent=2), "", msg, parser_diag

    caller = _call_vllm_direct if VLLM_ENDPOINTS else _call_gateway
    try:
        if mode_choice == "compare_both":
            (d_rdm, tr_rdm, dt_rdm), (d_s2, tr_s2, dt_s2) = await _run_pair(caller, html_text, url, schema_obj, query, tau)
            md = _summarize_trace_markdown(tr_rdm, dt_rdm) + "\n\n---\n\n" + _summarize_trace_markdown(tr_s2, dt_s2)
            trace_json = json.dumps({"rdm_hybrid_trace": tr_rdm, "s2_fullpage_trace": tr_s2, "parser_4channel": json.loads(parser_diag)}, indent=2, ensure_ascii=False)
            return (
                json.dumps(d_rdm, indent=2, ensure_ascii=False),
                json.dumps(d_s2, indent=2, ensure_ascii=False),
                md,
                trace_json,
            )
        actual_mode = "s2_fullpage" if mode_choice == "s2_fullpage" else "rdm_hybrid"
        data, tr, dt = await caller(actual_mode, html_text, url, schema_obj, query, tau)
        md = _summarize_trace_markdown(tr, dt)
        trace_json = json.dumps({"trace": tr, "parser_4channel": json.loads(parser_diag)}, indent=2, ensure_ascii=False)
        if actual_mode == "rdm_hybrid":
            return json.dumps(data, indent=2, ensure_ascii=False), "(Switch mode to 'compare_both' or 's2_fullpage' to view S2 output)", md, trace_json
        return "(Switch mode to 'compare_both' or 'rdm_hybrid' to view RDM output)", json.dumps(data, indent=2, ensure_ascii=False), md, trace_json
    except Exception as exc:
        err_s = json.dumps({"error": str(exc)[:400]}, indent=2, ensure_ascii=False)
        return err_s, err_s, f"**Backend Error**: `{str(exc)[:300]}`", parser_diag


async def _run_pair(caller, html_text: str, url: str, schema_obj: dict[str, Any], query: str, tau: float):
    import asyncio as _aio
    return await _aio.gather(
        caller("rdm_hybrid", html_text, url, schema_obj, query, tau),
        caller("s2_fullpage", html_text, url, schema_obj, query, tau),
    )


def load_example(idx: int) -> tuple[str, str, str, str]:
    ex = EXAMPLES[idx]
    return ex["html"], ex["url"], ex["schema"], ex["query"]


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="WebExtract-RDM — Recursive Decision & Dual-System Web Extraction Demo") as demo:
        gr.Markdown(
            "# WebExtract-RDM: Calibrated Recursive Decision & System-1 ↔ System-2 Web Extraction\n"
            "Paste raw **HTML** and a target **JSON Schema** (plus an optional natural-language filter/span instruction) "
            "to inspect the 4-channel DOM representation, toggle between **`rdm_hybrid`** (Recursive System-1 + `p_span` Gate + GFM Set Decoding) "
            "and **`s2_fullpage`** (Equal-Evidence Full-Page Autoregressive Generation), and audit the full decision trace."
        )

        ex_dd = gr.Dropdown(
            choices=[(ex["title"], i) for i, ex in enumerate(EXAMPLES)],
            value=0,
            label="Load Built-In Benchmark Example",
        )

        with gr.Row():
            with gr.Column(scale=6):
                url_in = gr.Textbox(label="Page Base URL (used only for deterministic relative @href/@src resolution — no outbound fetch)", value=EXAMPLES[0]["url"])
                html_in = gr.Code(label="Input Raw HTML", language="html", value=EXAMPLES[0]["html"], lines=14)
            with gr.Column(scale=5):
                schema_in = gr.Code(label="Target JSON Schema", language="json", value=EXAMPLES[0]["schema"], lines=11)
                query_in = gr.Textbox(label="Optional Natural-Language Extraction / Filtering Query", value=EXAMPLES[0]["query"], lines=2)
                with gr.Row():
                    mode_in = gr.Radio(
                        choices=["rdm_hybrid", "s2_fullpage", "compare_both"],
                        value="compare_both",
                        label="Execution Mode",
                    )
                    tau_in = gr.Slider(minimum=0.05, maximum=0.95, value=0.15, step=0.05, label="p_span Gate Threshold (τ)")
                run_btn = gr.Button("Run Extraction & Audit Decision Trace", variant="primary")

        trace_md_out = gr.Markdown(label="Decision Trace Summary")
        with gr.Row():
            rdm_out = gr.Code(label="WebExtract-RDM (`rdm_hybrid`) JSON Output", language="json", lines=12)
            s2_out = gr.Code(label="Equal-Evidence Direct (`s2_fullpage`) JSON Output", language="json", lines=12)
        raw_trace_out = gr.Code(label="Full Auditable Decision Trace & 4-Channel Parser Diagnostics (JSON)", language="json", lines=14)

        run_btn.click(
            fn=run_extraction,
            inputs=[html_in, url_in, schema_in, query_in, mode_in, tau_in],
            outputs=[rdm_out, s2_out, trace_md_out, raw_trace_out],
        )

        ex_dd.change(fn=load_example, inputs=[ex_dd], outputs=[html_in, url_in, schema_in, query_in])

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.queue(default_concurrency_limit=8, max_size=32).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
    )
