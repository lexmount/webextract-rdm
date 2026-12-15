"""Unified 3-Benchmark Evaluation Runner for WebExtract-RDM.

Runs on Zyte-140, SWDE-800, and LexBench-Web-Extract (verified offline HTML pages)
with multi-replica async concurrency, sticky prefix routing, checkpointing, and official Webstone scoring.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from webextract.benchmarks import (
    PRODUCT_SCHEMA,
    load_swde,
    load_zyte,
    score_swde,
    score_web_extract_catalog,
    score_zyte,
)
from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid, extract_s2_fullpage


async def run_zyte(
    client: DualSystemClient,
    zyte_dir: Path,
    mode: str,
    concurrency: int,
    limit: int,
    out_dir: Path,
    s1_thinking: str = "off",
) -> dict[str, Any]:
    cases = load_zyte(zyte_dir)
    if limit > 0:
        cases = cases[:limit]
    sem = asyncio.Semaphore(concurrency)
    preds: dict[str, dict[str, Any]] = {}
    traces: dict[str, Any] = {}
    latencies: list[float] = []

    async def handle(c):
        async with sem:
            t0 = time.perf_counter()
            try:
                if mode == "s2_fullpage":
                    pred = await extract_s2_fullpage(client, c.id, c.html, c.url, PRODUCT_SCHEMA)
                    tr = {"mode": "s2_fullpage"}
                else:
                    pred, tr = await extract_rdm_hybrid(
                        client, c.id, c.html, c.url, PRODUCT_SCHEMA, allow_s2_span=False, s1_thinking=s1_thinking
                    )
            except Exception as e:
                pred = {"price": None, "sku": None, "availability": None}
                tr = {"error": str(e)[:300]}
            dt = time.perf_counter() - t0
            preds[c.id] = pred
            traces[c.id] = {**tr, "elapsed_s": round(dt, 3)}
            latencies.append(dt)

    t_all = time.perf_counter()
    await asyncio.gather(*(handle(c) for c in cases))
    wall = time.perf_counter() - t_all

    score_sq = score_zyte(cases, preds, view="source_qualified")
    score_orig = score_zyte(cases, preds, view="original")
    lat_sorted = sorted(latencies)
    summary = {
        "benchmark": "zyte",
        "mode": mode,
        "cases": len(cases),
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "p50_time_s": round(lat_sorted[len(lat_sorted) // 2], 3) if lat_sorted else 0.0,
        "p95_time_s": round(lat_sorted[int(len(lat_sorted) * 0.95)], 3) if lat_sorted else 0.0,
        "source_qualified": {k: v for k, v in score_sq.items() if k != "errors"},
        "original": {k: v for k, v in score_orig.items() if k != "errors"},
        "usage": client.summary(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"zyte_{mode}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / f"zyte_{mode}_preds.json").write_text(json.dumps(preds, indent=2, ensure_ascii=False))
    (out_dir / f"zyte_{mode}_errors.json").write_text(json.dumps(score_sq["errors"], indent=2, ensure_ascii=False))
    (out_dir / f"zyte_{mode}_traces.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False))
    print(
        f"[ZYTE {mode}] SQ page_exact={score_sq['page_exact']:.2f}% ({score_sq['page_exact_count']}/{len(cases)}) | "
        f"Price={score_sq['price_f1']:.3f} SKU={score_sq['sku_f1']:.3f} Stock={score_sq['stock_f1']:.3f} "
        f"OOS={score_sq['out_of_stock_f1']:.3f} Null={score_sq['null_count']} | "
        f"mean={summary['mean_time_s']}s wall={summary['wall_seconds']}s"
    )
    return summary


async def run_swde(
    client: DualSystemClient,
    inputs_jsonl: Path,
    gt_root: Path,
    mode: str,
    concurrency: int,
    limit: int,
    out_dir: Path,
    s1_thinking: str = "off",
) -> dict[str, Any]:
    cases = load_swde(inputs_jsonl, gt_root)
    if limit > 0:
        # Stratified sample across domains when limit > 0
        by_dom: dict[str, list] = {}
        for c in cases:
            by_dom.setdefault(c.domain, []).append(c)
        picked = []
        per_dom = max(1, limit // len(by_dom))
        for dom in sorted(by_dom):
            picked.extend(by_dom[dom][:per_dom])
        cases = picked[:limit]

    sem = asyncio.Semaphore(concurrency)
    preds: dict[str, dict[str, list[str]]] = {}
    latencies: list[float] = []
    traces: dict[str, Any] = {}
    done = 0
    err_logged = 0

    async def handle(c):
        nonlocal done, err_logged
        async with sem:
            t0 = time.perf_counter()
            try:
                if mode == "s2_fullpage":
                    pred = await extract_s2_fullpage(client, c.id, c.html, c.url, c.schema)
                    tr: dict[str, Any] = {"mode": "s2_fullpage"}
                else:
                    pred, tr = await extract_rdm_hybrid(
                        client, c.id, c.html, c.url, c.schema, allow_s2_span=False, s1_thinking=s1_thinking
                    )
            except Exception as e:
                pred = {f: [] for f in c.fields}
                tr = {"error": str(e)[:300]}
                if err_logged < 5:
                    err_logged += 1
                    print(f"  [SWDE {mode} ERR] {c.id}: {e}", flush=True)
            dt = time.perf_counter() - t0
            preds[c.id] = pred
            traces[c.id] = {**tr, "elapsed_s": round(dt, 3)}
            latencies.append(dt)
            done += 1
            if done % 100 == 0 or done == len(cases):
                print(f"  [SWDE {mode}] progress {done}/{len(cases)} (avg {sum(latencies)/done:.2f}s/page)", flush=True)

    t_all = time.perf_counter()
    await asyncio.gather(*(handle(c) for c in cases))
    wall = time.perf_counter() - t_all

    sc_ws = score_swde(cases, preds, text_matching="whitespace", exclude_unavailable=True)
    lat_sorted = sorted(latencies)
    summary = {
        "benchmark": "swde",
        "mode": mode,
        "cases": len(cases),
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "p50_time_s": round(lat_sorted[len(lat_sorted) // 2], 3) if lat_sorted else 0.0,
        "p95_time_s": round(lat_sorted[int(len(lat_sorted) * 0.95)], 3) if lat_sorted else 0.0,
        "scores": sc_ws,
        "usage": client.summary(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"swde_{mode}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / f"swde_{mode}_preds.json").write_text(json.dumps(preds, indent=2, ensure_ascii=False))
    (out_dir / f"swde_{mode}_traces.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False))
    print(
        f"[SWDE {mode}] Page-hit F1={sc_ws['page_hit_macro_f1']*100:.2f}% | "
        f"Value micro F1={sc_ws['value_micro_f1']*100:.2f}% | Field-set exact={sc_ws['field_set_exact']:.2f}% | "
        f"Full-page exact={sc_ws['page_exact']:.2f}% ({sc_ws['page_exact_count']}) | "
        f"Null={sc_ws['null_count']} | mean={summary['mean_time_s']}s wall={summary['wall_seconds']}s"
    )
    return summary


async def run_web_extract(
    client: DualSystemClient,
    catalog_path: Path,
    html_dir: Path,
    mode: str,
    concurrency: int,
    limit: int,
    out_dir: Path,
    s1_thinking: str = "off",
) -> dict[str, Any]:
    raw_cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    # Select ONLY verified offline pages where HTML exists and all gold leaves appear in HTML
    verified_pages = []
    for p in raw_cat["pages"]:
        hf = html_dir / f"{p['id']}.html"
        mf = html_dir / f"{p['id']}.meta.json"
        if not hf.exists() or not mf.exists():
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        if not meta.get("ok"):
            continue
        # Double-check normalized leaves presence
        raw_b = hf.read_bytes()
        try:
            txt = raw_b.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw_b.decode("latin-1")
        from webextract.parser import norm_ws

        nt = norm_ws(txt)
        all_ok = True
        for q in p["queries"]:
            for lf in q.get("evidence", {}).get("leaves", []):
                rv = lf.get("raw_value", "")
                if rv and norm_ws(rv) not in nt and rv not in txt:
                    all_ok = False
                    break
            if not all_ok:
                break
        if all_ok:
            verified_pages.append((p, txt))

    if limit > 0:
        verified_pages = verified_pages[:limit]

    sub_catalog = {**raw_cat, "pages": [p for p, _ in verified_pages]}
    sem = asyncio.Semaphore(concurrency)
    preds: dict[str, Any] = {}
    traces: dict[str, Any] = {}
    latencies: list[float] = []

    async def handle_query(p: dict, html_str: str, q: dict):
        key = f"{p['id']}::{q['id']}"
        async with sem:
            t0 = time.perf_counter()
            try:
                if mode == "s2_fullpage":
                    pred = await extract_s2_fullpage(client, p["id"], html_str, p["url"], q["schema"], q["query"])
                    tr = {"mode": "s2_fullpage"}
                else:
                    pred, tr = await extract_rdm_hybrid(
                        client, p["id"], html_str, p["url"], q["schema"], q["query"], allow_s2_span=True, s1_thinking=s1_thinking
                    )
            except Exception as e:
                pred = {}
                tr = {"error": str(e)[:300]}
            dt = time.perf_counter() - t0
            preds[key] = pred
            traces[key] = {**tr, "elapsed_s": round(dt, 3)}
            latencies.append(dt)

    t_all = time.perf_counter()
    tasks = [handle_query(p, h, q) for p, h in verified_pages for q in p["queries"]]
    await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_all

    sc = score_web_extract_catalog(sub_catalog, preds)
    lat_sorted = sorted(latencies)
    summary = {
        "benchmark": "lexbench-web-extract",
        "mode": mode,
        "verified_pages": len(verified_pages),
        "queries": sc["queries"],
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "p50_time_s": round(lat_sorted[len(lat_sorted) // 2], 3) if lat_sorted else 0.0,
        "p95_time_s": round(lat_sorted[int(len(lat_sorted) * 0.95)], 3) if lat_sorted else 0.0,
        "scores": {k: v for k, v in sc.items() if k != "errors"},
        "usage": client.summary(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"web_extract_{mode}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / f"web_extract_{mode}_errors.json").write_text(json.dumps(sc["errors"][:100], indent=2, ensure_ascii=False))
    (out_dir / f"web_extract_{mode}_traces.json").write_text(json.dumps(traces, indent=2, ensure_ascii=False))
    print(
        f"[WEB-EXTRACT {mode}] Query Acc={sc['query_accuracy']:.2f}% ({sc['query_accepted_count']}) | "
        f"Schema Valid={sc['schema_valid_rate']:.2f}% | Page All-Correct={sc['page_all_correct']:.2f}% ({sc['page_all_correct_count']}) | "
        f"mean={summary['mean_time_s']}s wall={summary['wall_seconds']}s"
    )
    return summary


def _resolve(root: Path, *rels: str) -> Path:
    for r in rels:
        p = root / r
        if p.exists():
            return p
    return root / rels[0]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="+", required=True)
    ap.add_argument("--s2-model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--benchmarks-root", type=Path, required=True)
    ap.add_argument("--suite", choices=["zyte", "swde", "web_extract", "all"], default="all")
    ap.add_argument("--mode", choices=["rdm_hybrid", "s2_fullpage"], default="rdm_hybrid")
    ap.add_argument("--s1-thinking", choices=["off", "auto", "on"], default="off")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    client = DualSystemClient(args.endpoints, s2_model=args.s2_model, max_inflight_per_endpoint=6)
    try:
        broot = args.benchmarks_root
        if args.suite in ("zyte", "all"):
            zyte_dir = _resolve(broot, "zyte/extracted", "benchmarks/zyte/extracted")
            await run_zyte(client, zyte_dir, args.mode, args.concurrency, args.limit, args.out_dir, args.s1_thinking)
        if args.suite in ("swde", "all"):
            swde_in = _resolve(broot, "swde/inputs.jsonl", "benchmarks/swde/inputs.jsonl")
            swde_gt = _resolve(broot, "swde/groundtruth_extracted", "benchmarks/swde/groundtruth_extracted")
            await run_swde(
                client,
                swde_in,
                swde_gt,
                args.mode,
                args.concurrency,
                args.limit,
                args.out_dir,
                args.s1_thinking,
            )
        if args.suite in ("web_extract", "all"):
            we_cat = _resolve(
                broot,
                "web_extract_data/definitions/snapshot-mirror.json",
                "../web_extract_data/definitions/snapshot-mirror.json",
            )
            we_html = _resolve(broot, "web_extract_html", "benchmarks/web_extract_html")
            await run_web_extract(
                client,
                we_cat,
                we_html,
                args.mode,
                args.concurrency,
                args.limit,
                args.out_dir,
                args.s1_thinking,
            )
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
