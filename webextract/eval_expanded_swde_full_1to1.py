"""1:1 Full Official Expanded-SWDE Evaluation (ALL 21 sites, 297 attributes, 100 pages/site = 2,100 pages).

Matches BOTH:
  - AutoScraper (EMNLP 2024, EZ-hwh/AutoScraper `run_swde_et/schema.py` + `run_swde/evaluate.py`)
  - LiveWeb-IE (ICLR 2026, arXiv:2603.13773 Table 5 / Appendix B.2: 100 pages/website, macro P/R/F1 across attributes)
Uses original SWDE raw HTML (`movie`, `nbaplayer`, `university`), original Lockard et al. (2019) Expanded-SWDE GT,
and pure `Qwen4-35B-A3B` (`extract_rdm_hybrid`, zero site hardcoding).
"""
from __future__ import annotations

import argparse
import asyncio
import html as html_lib
import importlib.util
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid, extract_s2_fullpage


def _load_autoscraper_schema(schema_py: Path) -> dict[str, list[str]]:
    spec = importlib.util.spec_from_file_location("autoscraper_eswde_schema", str(schema_py))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SCHEMA


def _normalize_autoscraper(text: str) -> str:
    """Exact normalization matching EZ-hwh/AutoScraper/run_swde/evaluate.py."""
    if not text:
        return ""
    text = html_lib.unescape(str(text))
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", "", text)
    return text.strip().lower()


def _normalize_list(vals: list[str]) -> set[str]:
    out = set()
    for v in vals:
        nv = _normalize_autoscraper(v)
        if nv:
            out.add(nv)
    return out


async def run_expanded_swde_full(
    endpoints: list[str],
    swde_raw_dir: Path,
    swde_gt_dir: Path,
    schema_py: Path,
    out_dir: Path,
    pages_per_site: int,
    concurrency: int,
    max_inflight_per_endpoint: int,
    mode: str = "rdm",
    s2_model: str = "Qwen/Qwen4-35B-A3B",
) -> dict[str, Any]:
    schema_map = _load_autoscraper_schema(schema_py)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "expanded_swde_full_pages.jsonl"

    # Load already-done (site, page) records for resumability
    done_records: dict[tuple[str, str], dict[str, list[str]]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_records[(rec["site"], rec["page"])] = rec["pred"]
        print(f"[ESWDE-FULL] Resuming with {len(done_records)} already-completed pages", flush=True)

    # Assemble ALL 21 sites x pages_per_site pages (sorted deterministically 0000.htm .. 0099.htm)
    site_gts: dict[str, dict[str, dict[str, list[str]]]] = {}
    work_items: list[tuple[str, str, str, Path, list[str]]] = []
    for site_key, attrs in sorted(schema_map.items()):
        vertical = site_key.split("-", 1)[0]
        gt_file = swde_gt_dir / vertical / f"{site_key}.json"
        raw_site_dir = swde_raw_dir / vertical / site_key
        assert gt_file.exists(), f"Missing GT file: {gt_file}"
        assert raw_site_dir.exists(), f"Missing raw HTML dir: {raw_site_dir}"
        gt_data = json.loads(gt_file.read_text(encoding="utf-8"))
        site_gts[site_key] = gt_data
        # Match AutoScraper: sorted first N pages that exist in both raw HTML and GT
        html_files = sorted(raw_site_dir.glob("*.htm*"))
        selected = [hp for hp in html_files if hp.name in gt_data][:pages_per_site]
        for hp in selected:
            work_items.append((vertical, site_key, hp.name, hp, attrs))

    tot_pages = len(work_items)
    tot_attrs = sum(len(v) for v in schema_map.values())
    print(
        f"[ESWDE-FULL-1TO1] Loaded ALL {len(schema_map)} sites / {tot_attrs} attributes / {tot_pages} pages "
        f"({pages_per_site} pages/site)",
        flush=True,
    )

    client = DualSystemClient(
        endpoints,
        s2_model=s2_model,
        max_inflight_per_endpoint=max_inflight_per_endpoint,
        timeout=180.0,
    )
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    t0 = time.perf_counter()
    done_new = 0

    async def process_one(vertical: str, site_key: str, page_name: str, hp: Path, attrs: list[str]) -> None:
        nonlocal done_new
        raw_html = hp.read_text(encoding="utf-8", errors="replace")
        # Clean attribute descriptions matching natural web schema (zero site hardcoding)
        props: dict[str, Any] = {}
        for a in attrs:
            clean_desc = a.replace("&&&", " - ").replace("|", " > ").strip(" :")
            props[a] = {
                "type": "array",
                "items": {"type": "string"},
                "description": f"{clean_desc} (domain: {vertical})",
            }
        schema = {"type": "object", "properties": props, "required": list(attrs)}
        page_key = f"eswde_{site_key}_{page_name}"
        url = f"https://{site_key.split('(')[0]}.swde.example/{page_name}"

        async with sem:
            try:
                if mode == "s2_fullpage":
                    pred_raw = await extract_s2_fullpage(
                        client, page_key, raw_html, url, schema, max_chars=24000, max_tokens=2048
                    )
                else:
                    pred_raw, _ = await extract_rdm_hybrid(
                        client, page_key, raw_html, url, schema, query="", allow_s2_span=False, s1_thinking="off"
                    )
                pred: dict[str, list[str]] = {}
                for fn in attrs:
                    v = pred_raw.get(fn)
                    if isinstance(v, list):
                        pred[fn] = [str(x) for x in v if str(x).strip()]
                    elif isinstance(v, str) and v.strip():
                        pred[fn] = [v.strip()]
                    else:
                        pred[fn] = []
            except Exception:
                pred = {fn: [] for fn in attrs}

        async with write_lock:
            done_records[(site_key, page_name)] = pred
            with ckpt_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps({"site": site_key, "page": page_name, "pred": pred}, ensure_ascii=False) + "\n")
            done_new += 1
            done_tot = len(done_records)
            if done_tot % 50 == 0 or done_tot == tot_pages:
                dt = time.perf_counter() - t0
                pps = done_new / max(1.0, dt)
                eta = (tot_pages - done_tot) / max(0.01, pps) / 60.0
                print(
                    f"[ESWDE-FULL] pages {done_tot}/{tot_pages} | {pps:.2f} pages/s | elapsed={dt/60:.1f}m ETA={eta:.1f}m",
                    flush=True,
                )

    remaining = [w for w in work_items if (w[1], w[2]) not in done_records]
    try:
        await asyncio.gather(*(process_one(*w) for w in remaining))
    finally:
        usage = client.summary()
        await client.close()

    # Exact AutoScraper / LiveWeb-IE Table 5 scoring: per-(site, attr) TP/FP/FN across pages -> macro average!
    per_site_attr: dict[str, dict[str, dict[str, Any]]] = {}
    vert_f1s: dict[str, list[float]] = defaultdict(list)
    all_p, all_r, all_f1 = [], [], []
    # Also compute strict exact value micro F1 & page-hit macro F1 for full transparency
    g_tp = g_fp = g_fn = 0
    ph_f1s: list[float] = []

    for site_key, attrs in sorted(schema_map.items()):
        vertical = site_key.split("-", 1)[0]
        gt_data = site_gts[site_key]
        per_site_attr[site_key] = {}
        site_pages = [w[2] for w in work_items if w[1] == site_key]

        for a in attrs:
            tp = fp = fn = 0
            ph_tp = ph_fp = ph_fn = 0
            for pname in site_pages:
                gt_vals = _normalize_list(gt_data.get(pname, {}).get(a, []))
                pr_vals = _normalize_list(done_records.get((site_key, pname), {}).get(a, []))
                tp += len(pr_vals & gt_vals)
                fp += len(pr_vals - gt_vals)
                fn += len(gt_vals - pr_vals)
                # Page-hit (SWDE/LexBench style)
                if gt_vals:
                    if pr_vals & gt_vals:
                        ph_tp += 1
                    elif pr_vals:
                        ph_fp += 1
                        ph_fn += 1
                    else:
                        ph_fn += 1
                elif pr_vals:
                    ph_fp += 1

            g_tp += tp
            g_fp += fp
            g_fn += fn
            # Exact AutoScraper evaluate.py formula:
            p = (tp + 1e-12) / (tp + fp + 1e-12)
            r = (tp + 1e-12) / (tp + fn + 1e-12)
            f1 = (2.0 * p * r) / (p + r + 1e-12)
            all_p.append(p)
            all_r.append(r)
            all_f1.append(f1)
            vert_f1s[vertical].append(f1)

            php = (ph_tp + 1e-12) / (ph_tp + ph_fp + 1e-12)
            phr = (ph_tp + 1e-12) / (ph_tp + ph_fn + 1e-12)
            phf1 = (2.0 * php * phr) / (php + phr + 1e-12)
            ph_f1s.append(phf1)

            per_site_attr[site_key][a] = {
                "P": round(p * 100.0, 2),
                "R": round(r * 100.0, 2),
                "F1": round(f1 * 100.0, 2),
                "TP": tp,
                "FP": fp,
                "FN": fn,
            }

    micro_p = g_tp / max(1, g_tp + g_fp)
    micro_r = g_tp / max(1, g_tp + g_fn)
    micro_f1 = 2 * micro_p * micro_r / max(1e-12, micro_p + micro_r)
    wall = time.perf_counter() - t0
    summary = {
        "benchmark": "expanded_swde_full_1to1_autoscraper_iclr26",
        "scorer": "EZ-hwh/AutoScraper run_swde/evaluate.py & LiveWeb-IE ICLR'26 Table 5 (per site-attr P/R/F1 macro average)",
        "sites": len(schema_map),
        "attributes": len(all_f1),
        "pages_per_site": pages_per_site,
        "total_pages": tot_pages,
        "wall_seconds": round(wall, 2),
        "macro_P": round(100.0 * sum(all_p) / max(1, len(all_p)), 2),
        "macro_R": round(100.0 * sum(all_r) / max(1, len(all_r)), 2),
        "macro_F1": round(100.0 * sum(all_f1) / max(1, len(all_f1)), 2),
        "page_hit_macro_F1": round(100.0 * sum(ph_f1s) / max(1, len(ph_f1s)), 2),
        "value_micro_F1": round(100.0 * micro_f1, 2),
        "by_vertical": {
            v: {
                "attributes": len(fs),
                "macro_F1": round(100.0 * sum(fs) / max(1, len(fs)), 2),
            }
            for v, fs in sorted(vert_f1s.items())
        },
        "by_site": {
            sk: {
                "attributes": len(amap),
                "macro_F1": round(sum(x["F1"] for x in amap.values()) / max(1, len(amap)), 2),
            }
            for sk, amap in sorted(per_site_attr.items())
        },
        "usage": usage,
    }
    (out_dir / "expanded_swde_full_1to1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "expanded_swde_full_1to1_per_attr.json").write_text(json.dumps(per_site_attr, indent=2, ensure_ascii=False))
    print(
        f"[ESWDE-FULL-DONE] {len(schema_map)} sites / {len(all_f1)} attrs / {tot_pages} pages: "
        f"Official Macro F1={summary['macro_F1']:.2f}% (P={summary['macro_P']:.2f}%, R={summary['macro_R']:.2f}%) | "
        f"Page-Hit Macro={summary['page_hit_macro_F1']:.2f}% | Value Micro={summary['value_micro_F1']:.2f}% | wall={wall/60:.1f}m",
        flush=True,
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="+", required=True)
    ap.add_argument("--swde-raw-dir", type=Path, default=Path("./data/planb_official_datasets/swde_raw"))
    ap.add_argument("--swde-gt-dir", type=Path, default=Path("./data/planb_official_datasets/swde_gt/dataset"))
    ap.add_argument("--schema-py", type=Path, default=Path("./data/planb_official_datasets/AutoScraper/run_swde_et/schema.py"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pages-per-site", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--max-inflight-per-endpoint", type=int, default=32)
    ap.add_argument("--mode", choices=["rdm", "s2_fullpage"], default="rdm")
    ap.add_argument("--s2-model", default="Qwen/Qwen4-35B-A3B")
    args = ap.parse_args()
    await run_expanded_swde_full(
        args.endpoints,
        args.swde_raw_dir,
        args.swde_gt_dir,
        args.schema_py,
        args.out_dir,
        args.pages_per_site,
        args.concurrency,
        args.max_inflight_per_endpoint,
        args.mode,
        args.s2_model,
    )


if __name__ == "__main__":
    asyncio.run(main())
