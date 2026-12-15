"""1:1 Full Official LiveWeb-IE Evaluation (ICLR 2026, sbY99/LiveWeb-IE: ALL 15 websites / 342 queries / Type I-IV).

Directly evaluates Qwen4-35B-A3B on the official ICLR 2026 LiveWeb-IE repository (`dataset.json`, `group.jsonl`,
and `groundtruth/`), live-fetching the real target URLs (with disk cache & polite per-domain rate limits),
extracting all attributes (text, hyperlink `@href`, image `@src`) via pure `extract_rdm_hybrid`, and computing
exact official per-query Precision / Recall / F1 aggregated by Type I, Type II, Type III, Type IV, and Overall
for direct 1:1 comparison against arXiv:2603.13773 Table 7 (GPT-4o+VGS 48.58%, Gemini-2.5-Flash+VGS 43.44%,
Qwen-2.5-72B+VGS 38.77%, GPT-4o+AutoScraper 26.76%, GPT-4o+CoT 24.60%, Human 86.60%).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import html as html_lib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid, extract_s2_fullpage

_URL_ATTR_RE = re.compile(
    r"(link|url|uri|href|image|img|photo|poster|thumb|logo|badge|banner|fanart|avatar|icon|pdf|video|youtube)",
    re.I,
)


def _parse_gt_file(p: Path) -> dict[str, list[str]]:
    """Exact fixed SWDE/LiveWeb-IE groundtruth parser (100% parity with Qwen4 & Decider Arena)."""
    out: dict[str, list[str]] = {}
    if not p.exists():
        return out
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    for ln in lines[2:]:
        if not ln.strip():
            continue
        m = re.match(r'^\s*"([^"]+)"\s+(\d+)(?:\s+(.*))?$', ln)
        if not m:
            m = re.match(r"^\s*(\S+)\s+(\d+)(?:\s+(.*))?$", ln)
        if not m:
            continue
        u = m.group(1).strip()
        cnt = int(m.group(2))
        rest = m.group(3) or ""
        if cnt == 0 or not rest.strip():
            vals: list[str] = []
        else:
            vals = [x.strip() for x in rest.split("\t") if x.strip() and x.strip() != "<NULL>"]
        out[u] = vals
    return out


def _norm_val(v: str, is_url: bool, page_url: str = "") -> str:
    s = html_lib.unescape(str(v or "")).replace("\xa0", " ").strip()
    if not s:
        return ""
    if is_url:
        try:
            abs_u = urljoin(page_url, s) if page_url else s
            sp = urlsplit(abs_u)
            if sp.scheme and sp.netloc:
                host = sp.netloc.lower()
                if host.startswith("www."):
                    host = host[4:]
                path = sp.path.rstrip("/")
                q = f"?{sp.query}" if sp.query else ""
                return f"{host}{path}{q}"
        except Exception:
            pass
        return s.rstrip("/").lower()
    return " ".join(s.lower().split())


def _url_cache_path(cache_dir: Path, url: str) -> Path:
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return cache_dir / h[:2] / f"{h}.html"


async def _fetch_live_urls(urls: list[str], cache_dir: Path, max_per_host: int = 4) -> dict[str, str]:
    """Politely live-fetch all unique URLs with per-host semaphore & persistent disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    to_fetch = [u for u in urls if not _url_cache_path(cache_dir, u).exists()]
    print(f"[LIVEWEB-FETCH] Total unique URLs={len(urls)} | cached={len(urls)-len(to_fetch)} | to_fetch={len(to_fetch)}", flush=True)

    if to_fetch:
        host_sems: dict[str, asyncio.Semaphore] = defaultdict(lambda: asyncio.Semaphore(max_per_host))
        global_sem = asyncio.Semaphore(48)
        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        ok = fail = 0
        t0 = time.perf_counter()

        async with httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=httpx.Timeout(12.0, connect=6.0, read=10.0),
            limits=httpx.Limits(max_connections=80, max_keepalive_connections=40),
        ) as hc:
            async def fetch_one(u: str) -> None:
                nonlocal ok, fail
                host = urlsplit(u).netloc.lower()
                cp = _url_cache_path(cache_dir, u)
                cp.parent.mkdir(parents=True, exist_ok=True)
                async with global_sem:
                    async with host_sems[host]:
                        html_text = ""
                        urls_try = [u]
                        if "huggingface.co" in host:
                            urls_try = [u.replace("huggingface.co", "hf-mirror.com"), u]
                        for attempt_u in urls_try:
                            for retry in range(2):
                                try:
                                    r = await asyncio.wait_for(hc.get(attempt_u), timeout=15.0)
                                    if r.status_code == 200 and len(r.text) > 100:
                                        html_text = r.text
                                        break
                                    if r.status_code in (403, 404, 405, 410):
                                        break
                                except Exception:
                                    await asyncio.sleep(0.4 * (retry + 1))
                            if html_text:
                                break
                        if html_text:
                            cp.write_text(html_text, encoding="utf-8", errors="ignore")
                            ok += 1
                        else:
                            cp.write_text("", encoding="utf-8")
                            fail += 1
                        if (ok + fail) % 200 == 0 or (ok + fail) == len(to_fetch):
                            print(
                                f"[LIVEWEB-FETCH] {ok+fail}/{len(to_fetch)} | ok={ok} fail={fail} | {time.perf_counter()-t0:.1f}s",
                                flush=True,
                            )

            await asyncio.gather(*(fetch_one(u) for u in to_fetch))

    status_map = {}
    for u in urls:
        cp = _url_cache_path(cache_dir, u)
        status_map[u] = "ok" if (cp.exists() and cp.stat().st_size > 100) else "empty"
    ok_tot = sum(1 for v in status_map.values() if v == "ok")
    print(f"[LIVEWEB-FETCH DONE] Live HTML available for {ok_tot}/{len(urls)} ({100*ok_tot/max(1,len(urls)):.1f}%) URLs", flush=True)
    return status_map


async def run_liveweb_ie_full(
    endpoints: list[str],
    repo_root: Path,
    cache_dir: Path,
    out_dir: Path,
    max_pages_per_group: int,
    concurrency: int,
    max_inflight_per_endpoint: int,
    mode: str = "rdm",
    s2_model: str = "Qwen/Qwen4-35B-A3B",
) -> dict[str, Any]:
    ds: dict[str, list[dict[str, Any]]] = json.loads((repo_root / "dataset.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "liveweb_ie_full_pages.jsonl"

    # Load group URLs & GT files for ALL 342 queries
    queries: list[dict[str, Any]] = []
    group_urls_map: dict[tuple[str, str], list[str]] = {}
    group_attr_meta: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    gt_cache: dict[str, dict[str, list[str]]] = {}

    for site_key, items in ds.items():
        # Load site's group.jsonl
        gp_path = repo_root / site_key / "group" / "group.jsonl"
        site_groups: dict[str, list[str]] = {}
        if gp_path.exists():
            for ln in gp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                for gid, gval in obj.items():
                    site_groups[gid] = list(gval.get("group_url") or [])

        for it in items:
            gid = it["group_id"]
            qtype = it["type"]
            is_multi = qtype in ("type_2", "type_4")
            urls = site_groups.get(gid, [])
            # Load GT for every attribute in this query
            attr_gt: dict[str, dict[str, list[str]]] = {}
            for attr, relp in it["label"].items():
                if relp not in gt_cache:
                    gt_cache[relp] = _parse_gt_file(repo_root / relp.lstrip("./"))
                attr_gt[attr] = gt_cache[relp]
                if not urls:
                    urls = list(gt_cache[relp].keys())
                # Track per-(site, group, attr) whether any query asks multi-value or URL
                prev = group_attr_meta[(site_key, gid)].get(attr)
                q_desc = it.get("query") or attr
                is_url = bool(_URL_ATTR_RE.search(attr))
                if prev is None:
                    group_attr_meta[(site_key, gid)][attr] = {
                        "multi": is_multi,
                        "is_url": is_url,
                        "desc": q_desc,
                    }
                else:
                    prev["multi"] = prev["multi"] or is_multi

            if max_pages_per_group > 0:
                urls = urls[:max_pages_per_group]
            group_urls_map[(site_key, gid)] = urls
            queries.append({**it, "site_key": site_key, "eval_urls": urls, "attr_gt": attr_gt})

    all_unique_urls = sorted({u for urls in group_urls_map.values() for u in urls})
    print(
        f"[LIVEWEB-FULL-1TO1] Loaded ALL {len(ds)} websites / {len(group_urls_map)} groups / "
        f"{len(queries)} queries / {len(all_unique_urls)} unique live URLs",
        flush=True,
    )

    # Step 1: Fetch all live URLs (cached on disk)
    fetch_status = await _fetch_live_urls(all_unique_urls, cache_dir)

    # Step 2: Load resumable page-group predictions
    # Key: (site_key, group_id, url) -> {attr: [values]}
    done_preds: dict[tuple[str, str, str], dict[str, list[str]]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_preds[(rec["site"], rec["gid"], rec["url"])] = rec["pred"]
        print(f"[LIVEWEB-FULL] Resuming with {len(done_preds)} already-extracted pages", flush=True)

    # Build unique (site_key, gid, url) tasks (extract ALL attributes of a group on a page in ONE shared-prefix call!)
    tasks: list[tuple[str, str, str]] = []
    for (site_key, gid), urls in sorted(group_urls_map.items()):
        for u in urls:
            if (site_key, gid, u) not in done_preds:
                tasks.append((site_key, gid, u))

    print(f"[LIVEWEB-FULL] Remaining (site, group, url) extractions: {len(tasks)}", flush=True)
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

    async def extract_one(site_key: str, gid: str, url: str) -> None:
        nonlocal done_new
        attrs_meta = group_attr_meta[(site_key, gid)]
        cp = _url_cache_path(cache_dir, url)
        raw_html = cp.read_text(encoding="utf-8", errors="ignore") if cp.exists() else ""
        pred: dict[str, list[str]] = {a: [] for a in attrs_meta}

        if len(raw_html) > 100:
            props: dict[str, Any] = {}
            for a, meta in attrs_meta.items():
                if meta["multi"]:
                    item_s: dict[str, Any] = {"type": "string"}
                    if meta["is_url"]:
                        item_s["format"] = "uri"
                    props[a] = {"type": "array", "items": item_s, "description": f"{a} ({meta['desc']})"}
                else:
                    ps: dict[str, Any] = {"type": ["string", "null"], "description": f"{a} ({meta['desc']})"}
                    if meta["is_url"]:
                        ps["format"] = "uri"
                    props[a] = ps
            schema = {"type": "object", "properties": props, "required": list(props.keys())}
            page_key = f"lwie_{site_key}_{gid}_{hashlib.md5(url.encode()).hexdigest()[:10]}"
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
                    for a in attrs_meta:
                        v = pred_raw.get(a)
                        if isinstance(v, list):
                            pred[a] = [str(x).strip() for x in v if str(x).strip()]
                        elif isinstance(v, str) and v.strip():
                            pred[a] = [v.strip()]
                        else:
                            pred[a] = []
                except Exception:
                    pass

        async with write_lock:
            done_preds[(site_key, gid, url)] = pred
            with ckpt_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps({"site": site_key, "gid": gid, "url": url, "pred": pred}, ensure_ascii=False) + "\n")
            done_new += 1
            if done_new % 100 == 0 or done_new == len(tasks):
                dt = time.perf_counter() - t0
                pps = done_new / max(1.0, dt)
                eta = (len(tasks) - done_new) / max(0.01, pps) / 60.0
                print(
                    f"[LIVEWEB-FULL] extracted {done_new}/{len(tasks)} | {pps:.2f} pages/s | elapsed={dt/60:.1f}m ETA={eta:.1f}m",
                    flush=True,
                )

    try:
        await asyncio.gather(*(extract_one(*t) for t in tasks))
    finally:
        usage = client.summary()
        await client.close()

    # Step 3: Exact ICLR 2026 Table 7 scoring per query -> Type I / II / III / IV / Overall
    type_metrics: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    site_metrics: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    all_metrics: list[tuple[float, float, float]] = []
    # Also compute live-fetched-only metrics transparently in case any site blocked HTTP
    fetched_only_metrics: list[tuple[float, float, float]] = []

    for q in queries:
        sk = q["site_key"]
        gid = q["group_id"]
        qtype = q["type"]
        q_ps, q_rs, q_f1s = [], [], []
        q_ps_ok, q_rs_ok, q_f1s_ok = [], [], []
        for attr, gt_map in q["attr_gt"].items():
            is_url = bool(_URL_ATTR_RE.search(attr))
            tp = fp = fn = 0
            tp_ok = fp_ok = fn_ok = 0
            for u in q["eval_urls"]:
                gt_vals = {_norm_val(x, is_url, u) for x in gt_map.get(u, [])}
                gt_vals.discard("")
                pr_raw = done_preds.get((sk, gid, u), {}).get(attr, [])
                pr_vals = {_norm_val(x, is_url, u) for x in pr_raw}
                pr_vals.discard("")
                t_u = len(pr_vals & gt_vals)
                f_p = len(pr_vals - gt_vals)
                f_n = len(gt_vals - pr_vals)
                tp += t_u; fp += f_p; fn += f_n
                if fetch_status.get(u) == "ok":
                    tp_ok += t_u; fp_ok += f_p; fn_ok += f_n

            p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
            r = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            q_ps.append(p); q_rs.append(r); q_f1s.append(f1)

            if (tp_ok + fp_ok + fn_ok) > 0:
                po = tp_ok / (tp_ok + fp_ok) if (tp_ok + fp_ok) > 0 else 0.0
                ro = tp_ok / (tp_ok + fn_ok) if (tp_ok + fn_ok) > 0 else 0.0
                f1o = 2 * po * ro / (po + ro) if (po + ro) > 0 else 0.0
                q_ps_ok.append(po); q_rs_ok.append(ro); q_f1s_ok.append(f1o)

        qp = sum(q_ps) / max(1, len(q_ps))
        qr = sum(q_rs) / max(1, len(q_rs))
        qf1 = sum(q_f1s) / max(1, len(q_f1s))
        type_metrics[qtype].append((qp, qr, qf1))
        site_metrics[sk].append((qp, qr, qf1))
        all_metrics.append((qp, qr, qf1))
        if q_f1s_ok:
            fetched_only_metrics.append(
                (sum(q_ps_ok)/len(q_ps_ok), sum(q_rs_ok)/len(q_rs_ok), sum(q_f1s_ok)/len(q_f1s_ok))
            )

    def agg(lst: list[tuple[float, float, float]]) -> dict[str, Any]:
        n = max(1, len(lst))
        return {
            "n": len(lst),
            "P": round(100.0 * sum(x[0] for x in lst) / n, 2),
            "R": round(100.0 * sum(x[1] for x in lst) / n, 2),
            "F1": round(100.0 * sum(x[2] for x in lst) / n, 2),
        }

    wall = time.perf_counter() - t0
    ok_urls = sum(1 for v in fetch_status.values() if v == "ok")
    summary = {
        "benchmark": "liveweb_ie_full_1to1_iclr2026",
        "scorer": "ICLR 2026 arXiv:2603.13773 Table 7 (ALL 15 sites / 342 queries / Type I-IV + Overall P/R/F1)",
        "sites": len(ds),
        "groups": len(group_urls_map),
        "queries": len(queries),
        "unique_urls_total": len(all_unique_urls),
        "unique_urls_fetched_ok": ok_urls,
        "fetch_rate_pct": round(100.0 * ok_urls / max(1, len(all_unique_urls)), 2),
        "wall_seconds": round(wall, 2),
        "overall": agg(all_metrics),
        "overall_fetched_ok_only": agg(fetched_only_metrics),
        "by_type": {k: agg(v) for k, v in sorted(type_metrics.items())},
        "by_site": {k: agg(v) for k, v in sorted(site_metrics.items())},
        "usage": usage,
    }
    (out_dir / "liveweb_ie_full_1to1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    ov = summary["overall"]
    print(
        f"[LIVEWEB-FULL-DONE] {len(ds)} sites / {len(queries)} queries (live HTML {ok_urls}/{len(all_unique_urls)}): "
        f"Overall F1={ov['F1']:.2f}% (P={ov['P']:.2f}%, R={ov['R']:.2f}%) | "
        f"T1={summary['by_type']['type_1']['F1']:.2f}% T2={summary['by_type']['type_2']['F1']:.2f}% "
        f"T3={summary['by_type']['type_3']['F1']:.2f}% T4={summary['by_type']['type_4']['F1']:.2f}% | wall={wall/60:.1f}m",
        flush=True,
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="+", required=True)
    ap.add_argument("--repo-root", type=Path, default=Path("./data/planb_official_datasets/LiveWeb-IE/LiveWeb_IE"))
    ap.add_argument("--cache-dir", type=Path, default=Path("./data/planb_official_datasets/liveweb_live_cache"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-pages-per-group", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--max-inflight-per-endpoint", type=int, default=32)
    ap.add_argument("--mode", choices=["rdm", "s2_fullpage"], default="rdm")
    ap.add_argument("--s2-model", default="Qwen/Qwen4-35B-A3B")
    args = ap.parse_args()
    await run_liveweb_ie_full(
        args.endpoints,
        args.repo_root,
        args.cache_dir,
        args.out_dir,
        args.max_pages_per_group,
        args.concurrency,
        args.max_inflight_per_endpoint,
        args.mode,
        args.s2_model,
    )


if __name__ == "__main__":
    asyncio.run(main())
