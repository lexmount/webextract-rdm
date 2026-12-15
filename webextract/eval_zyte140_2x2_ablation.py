"""Controlled Same-Backbone 2x2 Ablation + Equal-Evidence Direct Baselines on Official Zyte Products (140 Pages).

Scores strictly against the unmodified upstream `scrapinghub/product-extraction-benchmark`
`dataset/ground-truth.json` (`view="original"`), reporting per-field F1 (`price`, `sku`, `availability`,
`InStock`, `OutOfStock`, `null_accuracy`) and 10,000-draw page-paired bootstrap 95% confidence intervals.

Evaluates 6 controlled arms on identical 140 archived HTML pages:
  - Cell A (`base_single`): Unfinetuned Base Qwen4-35B-A3B + Single-Layer S1 (no block pruning, no backtracking)
  - Cell B (`base_recursive`): Unfinetuned Base Qwen4-35B-A3B + Full Recursive RDM S1
  - Cell C (`sft_single`): SFT WebExtract-RDM + Single-Layer S1 (no block pruning, no backtracking)
  - Cell D (`sft_recursive`): SFT WebExtract-RDM + Full Recursive RDM S1
  - `base_equal_evidence_direct`: Unfinetuned Base Qwen4-35B-A3B Equal-Evidence 4-Channel Direct JSON
  - `external_equal_evidence_direct`: External General LLM (`deepseek-v4.1-flash`) on byte-identical prompts
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import httpx

from webextract.benchmarks import PRODUCT_SCHEMA, ZyteCase, load_zyte, score_zyte
from webextract.client import DualSystemClient
from webextract.micro_span_s1 import decide_tournament_16
from webextract.parser import parse_html
from webextract.rdm_extractor import (
    ABSENT_OPTION,
    STOCK_KEY_RE,
    _build_price_candidates,
    _build_sku_candidates,
    _clip_context_for_s2,
    _coerce_parsed_by_schema,
    _format_block_state,
    _parse_json_lenient,
    extract_rdm_hybrid,
)


async def extract_single_layer_zyte(client: DualSystemClient, case: ZyteCase) -> dict[str, Any]:
    """Single-layer selection control: identical candidate builder & tournament, NO Level-1 block pruning, NO backtracking."""
    page = await asyncio.to_thread(parse_html, case.html, case.url)
    all_bids = [b.bid for b in page.blocks if "cookie" not in b.noise_tags] or [b.bid for b in page.blocks]
    all_set = set(all_bids)
    full_state = _format_block_state(page, all_bids, max_chars=15000, include_attrs=False)

    stock_lines = []
    for mn in page.meta_nodes:
        if STOCK_KEY_RE.search(mn.key) or STOCK_KEY_RE.search(mn.value):
            stock_lines.append(f"[{mn.source}:{mn.key}] {mn.value}")
    for tn in page.text_nodes:
        if STOCK_KEY_RE.search(tn.text) and len(tn.text) <= 120:
            fl = f" ({','.join(tn.flags)})" if tn.flags else ""
            stock_lines.append(f"[DOM<{tn.tag}>{fl}] {tn.text}")
    stock_state = (full_state + "\n\n[Availability / Stock / Button Signals]\n" + "\n".join(stock_lines[:30])) if stock_lines else full_state

    # 1. price
    p_cands = _build_price_candidates(page, all_set, max_opts=30)
    if p_cands:
        p_tr = await decide_tournament_16(
            client,
            case.id,
            state=full_state,
            question=(
                "Which candidate is the exact `price` (Current selling price of the main product) of the main entity on this page? "
                "Ignore strikethrough/original prices, shipping fees, product weights, and recommended/other products."
            ),
            substantive_options=[c[0] for c in p_cands],
            absent_option=ABSENT_OPTION,
            thinking="off",
        )
        price_val = float(p_cands[p_tr["cand_index"]][1]) if p_tr["cand_index"] is not None else None
    else:
        price_val = None

    # 2. sku
    s_cands = _build_sku_candidates(page, all_set, max_opts=45)
    if s_cands:
        s_tr = await decide_tournament_16(
            client,
            case.id,
            state=full_state,
            question=(
                "Which candidate is the exact `sku` (Primary product SKU / identifier) of the main product? "
                "Prefer the primary product SKU / Product Code / Ref / ASIN / GTIN / EAN "
                "(explicit visible SKU/Product-Code label, primary Product JSON-LD sku/productID, form product_id, or canonical URL ID); "
                "ignore internal sub-offer/category tokens, tracking/session IDs, and generic model names when a SKU exists."
            ),
            substantive_options=[c[0] for c in s_cands],
            absent_option=ABSENT_OPTION,
            thinking="off",
        )
        sku_val = s_cands[s_tr["cand_index"]][1] if s_tr["cand_index"] is not None else None
    else:
        sku_val = None

    # 3. availability
    enum_vals = ["InStock", "OutOfStock", None]
    opt_labels = [
        "InStock: use when the main product is explicitly available, purchasable, or in stock (e.g., Add to Cart / In Stock)",
        "OutOfStock: use when the main product is explicitly unavailable, sold out, or out of stock",
        "null: use when stock status or value is not stated and cannot be determined",
    ]
    r_av = await client.decide(
        case.id,
        kind="choice",
        state=stock_state,
        question="What is the exact value of `availability` (Availability status of the main product) for the main entity on this page?",
        options=opt_labels,
        thinking="off",
    )
    avail_val = enum_vals[int(r_av["choice_index"])]
    return {"price": price_val, "sku": sku_val, "availability": avail_val}


def build_equal_evidence_zyte_prompt(case: ZyteCase) -> tuple[str, str]:
    page = parse_html(case.html, case.url)
    non_cookie = [b.bid for b in page.blocks if "cookie" not in b.noise_tags] or [b.bid for b in page.blocks]
    state = _clip_context_for_s2(
        _format_block_state(page, non_cookie, max_chars=38000, include_attrs=True),
        PRODUCT_SCHEMA,
        "",
        hard_char_cap=38000,
        max_out_tokens=2048,
    )
    sys_prompt = (
        "You are a precise structured web data extractor. "
        "Extract ONLY facts explicitly supported by the page content, tables, attributes, or structured metadata. "
        "Return valid JSON matching the JSON Schema (`price`, `sku`, `availability` in ['InStock', 'OutOfStock', null]). "
        "Copy strings verbatim from the page without abbreviating. Return null if a field is absent."
    )
    user_prompt = (
        f"JSON Schema:\n{json.dumps(PRODUCT_SCHEMA, ensure_ascii=False)}\n\n"
        f"Webpage:\n{state}\n\nReturn ONLY valid JSON:"
    )
    return sys_prompt, user_prompt


async def run_arm_s1(
    cases: list[ZyteCase],
    endpoints: list[str],
    single_layer: bool,
    concurrency: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], float]:
    client = DualSystemClient(endpoints, s2_model="Qwen/Qwen4-35B-A3B", max_inflight_per_endpoint=16, timeout=120.0)
    sem = asyncio.Semaphore(min(concurrency, len(endpoints) * 14))
    preds: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()

    async def one(c: ZyteCase) -> None:
        async with sem:
            for att in range(3):
                try:
                    if single_layer:
                        pr = await extract_single_layer_zyte(client, c)
                    else:
                        pr, _ = await extract_rdm_hybrid(client, c.id, c.html, c.url, PRODUCT_SCHEMA, query="", allow_s2_span=False)
                    preds[c.id] = pr
                    return
                except Exception:
                    if att == 2:
                        preds[c.id] = {"price": None, "sku": None, "availability": None}
                    else:
                        await asyncio.sleep(0.5 * (att + 1))

    try:
        await asyncio.gather(*(one(c) for c in cases))
    finally:
        u = client.summary()
        await client.close()
    return preds, u, round(time.perf_counter() - t0, 2)


async def run_arm_direct_openai(
    cases: list[ZyteCase],
    prompts_map: dict[str, tuple[str, str]],
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    use_json_schema: bool,
    reasoning_effort: str = "",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    eps = [e.strip().rstrip("/") for e in base_url.split(",") if e.strip()]
    clients = [
        httpx.AsyncClient(
            base_url=ep,
            headers=headers,
            verify=False,
            trust_env=False,
            timeout=httpx.Timeout(120.0, connect=15.0),
            limits=httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency),
        )
        for ep in eps
    ]
    sem = asyncio.Semaphore(concurrency)
    preds: dict[str, dict[str, Any]] = {}
    pt_tot = ct_tot = rt_tot = errs = 0
    lock = asyncio.Lock()
    t0 = time.perf_counter()

    async def one(idx: int, c: ZyteCase) -> None:
        nonlocal pt_tot, ct_tot, rt_tot, errs
        sp, up = prompts_map[c.id]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            "max_tokens": 2048 if "qwen" in model.lower() else 4096,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["temperature"] = 0.0
        if "qwen" in model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "product", "schema": PRODUCT_SCHEMA, "strict": True},
            }
        else:
            payload["response_format"] = {"type": "json_object"}
        hc = clients[idx % len(clients)]
        pr: dict[str, Any] = {"price": None, "sku": None, "availability": None}
        pt = ct = rt = 0
        async with sem:
            for att in range(12):
                try:
                    path = "/chat/completions" if eps[0].endswith("/v1") else "/v1/chat/completions"
                    resp = await hc.post(path, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504) and att < 11:
                        ra = float(resp.headers.get("retry-after") or 0.0)
                        wait_s = max(ra, min(25.0, 2.0 * (1.55**att))) + random.uniform(0.2, 1.5)
                        await asyncio.sleep(wait_s)
                        continue
                    if resp.status_code == 400 and "response_format" in payload:
                        payload["response_format"] = {"type": "json_object"}
                        resp = await hc.post(path, json=payload)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    d = resp.json()
                    u = d.get("usage") or {}
                    pt = int(u.get("prompt_tokens") or 0)
                    ct = int(u.get("completion_tokens") or 0)
                    rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    parsed = _parse_json_lenient(d["choices"][0]["message"].get("content") or "")
                    pr = _coerce_parsed_by_schema(parsed, PRODUCT_SCHEMA)
                    break
                except Exception:
                    if att == 11:
                        errs += 1
                    else:
                        await asyncio.sleep(min(20.0, 1.5 * (1.5**att)) + random.uniform(0.2, 1.2))
        async with lock:
            preds[c.id] = pr
            pt_tot += pt
            ct_tot += ct
            rt_tot += rt

    try:
        await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))
    finally:
        await asyncio.gather(*(hc.aclose() for hc in clients))
    return preds, {"prompt_tokens": pt_tot, "completion_tokens": ct_tot, "reasoning_tokens": rt_tot, "errors": errs}, round(time.perf_counter() - t0, 2)


def bootstrap_zyte_effects(
    cases: list[ZyteCase],
    arms: dict[str, dict[str, dict[str, Any]]],
    draws: int = 10000,
    seed: int = 1211,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(cases)
    fields = ("price_f1", "sku_f1", "stock_f1")
    samples: dict[str, dict[str, list[float]]] = {
        eff: {f: [] for f in fields}
        for eff in ("recursion_sft_D_minus_C", "sft_recursive_D_minus_B", "interaction_DD_BC_CA", "D_minus_equal_evidence_base")
    }
    if not all(k in arms for k in ("A_base_single", "B_base_recursive", "C_sft_single", "D_sft_recursive", "base_equal_evidence_direct")):
        return {}
    for _ in range(draws):
        sub = rng.choices(cases, k=n)
        sA = score_zyte(sub, arms["A_base_single"], view="original")
        sB = score_zyte(sub, arms["B_base_recursive"], view="original")
        sC = score_zyte(sub, arms["C_sft_single"], view="original")
        sD = score_zyte(sub, arms["D_sft_recursive"], view="original")
        sE = score_zyte(sub, arms["base_equal_evidence_direct"], view="original")
        for f in fields:
            vA, vB, vC, vD, vE = 100 * sA[f], 100 * sB[f], 100 * sC[f], 100 * sD[f], 100 * sE[f]
            samples["recursion_sft_D_minus_C"][f].append(vD - vC)
            samples["sft_recursive_D_minus_B"][f].append(vD - vB)
            samples["interaction_DD_BC_CA"][f].append((vD - vB) - (vC - vA))
            samples["D_minus_equal_evidence_base"][f].append(vD - vE)

    out: dict[str, Any] = {}
    for eff, fmap in samples.items():
        out[eff] = {}
        for f, arr in fmap.items():
            arr.sort()
            out[eff][f] = [round(arr[round((draws - 1) * 0.025)], 2), round(arr[round((draws - 1) * 0.975)], 2)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zyte-root", type=Path, default=Path("/data3/sxh/webextract-models/benchmarks/zyte"))
    ap.add_argument("--prompts-jsonl", type=Path, default=None)
    ap.add_argument("--mode", choices=["all_local", "external_direct"], default="all_local")
    ap.add_argument("--sft-endpoints", default="http://127.0.0.1:18530,http://127.0.0.1:18531,http://127.0.0.1:18532,http://127.0.0.1:18533,http://127.0.0.1:18534")
    ap.add_argument("--base-endpoints", default="http://127.0.0.1:18536,http://127.0.0.1:18537")
    ap.add_argument("--external-url", default="")
    ap.add_argument("--external-model", default="deepseek-v4.1-flash")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "external_direct":
        assert args.prompts_jsonl and args.prompts_jsonl.exists()
        cases: list[ZyteCase] = []
        prompts_map: dict[str, tuple[str, str]] = {}
        for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                prompts_map[r["id"]] = (r["system_prompt"], r["user_prompt"])
                cases.append(
                    ZyteCase(
                        id=r["id"],
                        url=r["url"],
                        html="",
                        html_sha256=r["prompt_sha256"],
                        reference=r["reference"],
                        source_qualified_reference=r["reference"],
                    )
                )
        key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        preds, usage, wall = asyncio.run(
            run_arm_direct_openai(
                cases,
                prompts_map,
                args.external_url,
                key,
                args.external_model,
                concurrency=args.concurrency,
                use_json_schema=False,
                reasoning_effort=args.reasoning_effort,
            )
        )
        sc = score_zyte(cases, preds, view="original")
        res = {
            "model": args.external_model,
            "reasoning_effort": args.reasoning_effort or "none",
            "view": "original_upstream_ground_truth",
            "cases": len(cases),
            "wall_seconds": wall,
            "price_f1_pct": round(100.0 * sc["price_f1"], 2),
            "sku_f1_pct": round(100.0 * sc["sku_f1"], 2),
            "availability_f1_pct": round(100.0 * sc["stock_f1"], 2),
            "instock_f1_pct": round(100.0 * sc["per_attribute"]["InStock"]["f1"], 2),
            "out_of_stock_f1_pct": round(100.0 * sc["out_of_stock_f1"], 2),
            "null_accuracy_pct": round(sc["null_accuracy"], 2),
            "page_exact_pct": round(sc["page_exact"], 2),
            "usage": usage,
        }
        (args.out_dir / f"zyte140_direct_{args.external_model.replace('/', '_')}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (args.out_dir / f"zyte140_preds_{args.external_model.replace('/', '_')}.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return

    cases = load_zyte(args.zyte_root)
    prompts_map = {}
    p_jsonl = args.prompts_jsonl or (args.out_dir / "zyte140_equal_evidence_prompts.jsonl")
    with p_jsonl.open("w", encoding="utf-8") as pf:
        for c in cases:
            sp, up = build_equal_evidence_zyte_prompt(c)
            prompts_map[c.id] = (sp, up)
            psha = hashlib.sha256((sp + "\n---\n" + up).encode("utf-8")).hexdigest()
            pf.write(
                json.dumps(
                    {
                        "id": c.id,
                        "url": c.url,
                        "reference": c.reference,
                        "system_prompt": sp,
                        "user_prompt": up,
                        "prompt_sha256": psha,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    sft_eps = [e.strip() for e in args.sft_endpoints.split(",") if e.strip()]
    base_eps = [e.strip() for e in args.base_endpoints.split(",") if e.strip()]

    arms_preds: dict[str, dict[str, dict[str, Any]]] = {}
    arms_summary: dict[str, Any] = {}

    for arm_name, eps, single in [
        ("A_base_single", base_eps, True),
        ("B_base_recursive", base_eps, False),
        ("C_sft_single", sft_eps, True),
        ("D_sft_recursive", sft_eps, False),
    ]:
        pr, u, wall = asyncio.run(run_arm_s1(cases, eps, single_layer=single, concurrency=40))
        arms_preds[arm_name] = pr
        sc = score_zyte(cases, pr, view="original")
        arms_summary[arm_name] = {
            "price_f1_pct": round(100.0 * sc["price_f1"], 2),
            "sku_f1_pct": round(100.0 * sc["sku_f1"], 2),
            "availability_f1_pct": round(100.0 * sc["stock_f1"], 2),
            "instock_f1_pct": round(100.0 * sc["per_attribute"]["InStock"]["f1"], 2),
            "out_of_stock_f1_pct": round(100.0 * sc["out_of_stock_f1"], 2),
            "null_accuracy_pct": round(sc["null_accuracy"], 2),
            "page_exact_pct": round(sc["page_exact"], 2),
            "wall_seconds": wall,
            "usage": u,
        }
        print(f"[ZYTE-2x2 {arm_name}] {arms_summary[arm_name]}", flush=True)

    pr_eq, u_eq, wall_eq = asyncio.run(
        run_arm_direct_openai(cases, prompts_map, args.base_endpoints, "", "Qwen/Qwen4-35B-A3B", concurrency=40, use_json_schema=True)
    )
    arms_preds["base_equal_evidence_direct"] = pr_eq
    sc_eq = score_zyte(cases, pr_eq, view="original")
    arms_summary["base_equal_evidence_direct"] = {
        "price_f1_pct": round(100.0 * sc_eq["price_f1"], 2),
        "sku_f1_pct": round(100.0 * sc_eq["sku_f1"], 2),
        "availability_f1_pct": round(100.0 * sc_eq["stock_f1"], 2),
        "instock_f1_pct": round(100.0 * sc_eq["per_attribute"]["InStock"]["f1"], 2),
        "out_of_stock_f1_pct": round(100.0 * sc_eq["out_of_stock_f1"], 2),
        "null_accuracy_pct": round(sc_eq["null_accuracy"], 2),
        "page_exact_pct": round(sc_eq["page_exact"], 2),
        "wall_seconds": wall_eq,
        "usage": u_eq,
    }

    cis = bootstrap_zyte_effects(cases, arms_preds, draws=10000, seed=1211)
    full_out = {
        "benchmark": "zyte_products_140_official_upstream_gt",
        "arms": arms_summary,
        "bootstrap_95_ci_pp": cis,
    }
    (args.out_dir / "zyte140_2x2_summary.json").write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "zyte140_2x2_all_preds.json").write_text(json.dumps(arms_preds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(full_out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
