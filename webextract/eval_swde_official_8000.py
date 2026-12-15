"""Official 8,000-Page SWDE Evaluation (EMNLP 2024 AutoScraper / ICLR 2026 LiveWeb-IE Protocol).

Evaluates all 8 domains x 10 websites x sorted first 100 pages = 8,000 pages (320 site-attribute pairs)
directly on the original SWDE raw HTML archives and official groundtruth files.

Supports:
  1. `--mode rdm` (`--backend vllm | systemone | openrouter`):
       Pure System-1 RDM + GFM Set Decoding (`allow_s2_span=False`, `s2_calls=0`) across
       WebExtract-RDM, Unfinetuned Base Qwen4, self-hosted HF decision models (Wald-26B-A4B,
       JEV-35B, JEV-27B), and OpenRouter decision models (with `--max-usd` circuit breaker).
  2. `--mode s2_equal_evidence` (`--backend vllm | openai_compat`):
       Equal-Evidence 4-Channel Direct JSON Generation (`include_attrs=True`, `max_chars=38000`,
       `max_tokens=3072`, `temperature=0.0`) on Unfinetuned Base Qwen4 or external general LLMs
       (e.g., `deepseek-v4.1-flash`), optionally exporting/replaying byte-identical prompt bundles
       (`--dump-prompts-jsonl` / `--from-prompts-jsonl`) for strict input-evidence parity.

Scores predictions with:
  - Exact `EZ-hwh/AutoScraper/run_swde/evaluate.py` official scorer (all 320 pairs & 314 non-empty pairs)
  - Standard SIGIR'11 SWDE Page-Hit Macro F1 (`score_swde`, 314 non-empty pairs)
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import hashlib
import html as html_lib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import httpx

from webextract.benchmarks import SWDE_UNAVAILABLE_GROUPS, SWDECase, score_swde
from webextract.client import DualSystemClient
from webextract.eval_decider_arena import BatchedOpenRouterDecisionClient
from webextract.parser import parse_html
from webextract.rdm_extractor import (
    _clip_context_for_s2,
    _coerce_parsed_by_schema,
    _format_block_state,
    _parse_json_lenient,
    extract_rdm_hybrid,
)

AUTOSCRAPER_SWDE_SCHEMA: dict[str, list[str]] = {
    "auto": ["model", "price", "engine", "fuel_economy"],
    "book": ["title", "author", "isbn_13", "publisher", "publication_date"],
    "camera": ["model", "price", "manufacturer"],
    "job": ["title", "company", "location", "date_posted"],
    "movie": ["title", "director", "genre", "mpaa_rating"],
    "nbaplayer": ["name", "team", "height", "weight"],
    "restaurant": ["name", "address", "phone", "cuisine"],
    "university": ["name", "phone", "website", "type"],
}


def _normalize_autoscraper_exact(text: str) -> str:
    """Exact string normalization copied verbatim from EZ-hwh/AutoScraper/run_swde/evaluate.py."""
    text = str(text)
    text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&quot;", '"')
    text = text.replace("&#39;", "'").replace("&apos;", "'").replace("&#150;", "–").replace("&nbsp;", " ")
    text = text.replace("&#160;", " ").replace("&#039;", "'").replace("&#34;", '"').replace("&reg;", "®")
    text = text.replace("&rsquo;", "’").replace("&#8226;", "•").replace("&ndash;", "–").replace("&#x27;", "'")
    text = text.replace("&#40;", "(").replace("&#41;", ")").replace("&#47;", "/").replace("&#43;", "+")
    text = text.replace("&#035;", "#").replace("&#38;", "&").replace("&eacute;", "é").replace("&frac12;", "½")
    text = html_lib.unescape(text).replace("\xa0", " ")
    text = re.sub(r"\s+", "", text)
    return text.strip()


def load_swde_official_8000(
    swde_raw_dir: Path,
    swde_gt_dir: Path,
    pages_per_site: int = 100,
) -> list[SWDECase]:
    gt_dir = swde_gt_dir / "groundtruth" if (swde_gt_dir / "groundtruth").is_dir() else swde_gt_dir
    cases: list[SWDECase] = []

    for domain, attrs in AUTOSCRAPER_SWDE_SCHEMA.items():
        dom_dir = swde_raw_dir / domain
        if not dom_dir.is_dir():
            raise FileNotFoundError(f"Missing SWDE raw domain dir: {dom_dir}")
        site_dirs = sorted([d for d in dom_dir.iterdir() if d.is_dir()])
        for sd in site_dirs:
            website_name = sd.name.split("(")[0]
            # e.g. website_name = 'auto-aol' -> site = 'aol'
            site = website_name.split("-", 1)[1] if "-" in website_name else website_name
            gt_by_attr: dict[str, dict[str, list[str]]] = {}
            for item in attrs:
                gt_file = gt_dir / domain / f"{website_name}-{item}.txt"
                if not gt_file.exists():
                    raise FileNotFoundError(f"Missing SWDE GT file: {gt_file}")
                labels: dict[str, list[str]] = {}
                for line in gt_file.read_text(encoding="utf-8-sig", errors="replace").splitlines()[2:]:
                    if not line.strip():
                        continue
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) < 2:
                        continue
                    cnt = int(parts[1])
                    labels[parts[0].replace(".htm", "")] = [] if cnt == 0 else parts[2 : 2 + cnt]
                gt_by_attr[item] = labels

            fields = sorted(attrs)
            schema = {
                "type": "object",
                "properties": {
                    fld: {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            f"All {fld.replace('_', ' ')} values of the main {domain} "
                            "record, copied exactly from the page. Empty array if absent."
                        ),
                    }
                    for fld in fields
                },
                "required": fields,
                "additionalProperties": False,
            }
            html_files = sorted(sd.glob("*.htm*"))[:pages_per_site]
            for hp in html_files:
                stem = hp.stem
                cid = f"{domain}-{site}-{stem}"
                raw_bytes = hp.read_bytes()
                raw_html = raw_bytes.decode("utf-8", errors="replace")
                sha = hashlib.sha256(raw_bytes).hexdigest()
                url = f"http://swde.archive/{domain}/{site}/{hp.name}"
                values = {fld: list(gt_by_attr[fld].get(stem, [])) for fld in fields}
                cases.append(
                    SWDECase(
                        id=cid,
                        domain=domain,
                        site=site,
                        page_stem=stem,
                        url=url,
                        html=raw_html,
                        html_sha256=sha,
                        fields=fields,
                        schema=schema,
                        values=values,
                    )
                )
    return cases


def score_autoscraper_official(
    cases: list[SWDECase],
    predictions: dict[str, dict[str, list[str]]],
    *,
    lowercase: bool = False,
    exclude_unavailable: bool = False,
) -> dict[str, Any]:
    """Exact AutoScraper/run_swde/evaluate.py site-attribute macro P/R/F1 & Fully-Correct scorer."""
    by_site: dict[tuple[str, str], list[SWDECase]] = defaultdict(list)
    for c in cases:
        by_site[(c.domain, c.site)].append(c)

    summary: dict[str, Any] = {
        "Fully_correct": 0,
        "Precision_100": 0,
        "Recall_100": 0,
        "Unexecute": 0,
        "Overestimate": 0,
        "Else": 0,
        "Total_pairs": 0,
        "P": 0.0,
        "R": 0.0,
        "F1": 0.0,
    }
    by_domain: dict[str, list[float]] = defaultdict(list)

    def _norm_set(vals: list[str]) -> set[str]:
        out: set[str] = set()
        for v in vals:
            if not isinstance(v, str):
                v = str(v)
            nv = _normalize_autoscraper_exact(v)
            if lowercase:
                nv = nv.lower()
            if nv:
                out.add(nv)
        return out

    for (domain, site), scases in sorted(by_site.items()):
        for item in AUTOSCRAPER_SWDE_SCHEMA[domain]:
            if exclude_unavailable and (domain, site, item) in SWDE_UNAVAILABLE_GROUPS:
                continue
            tp = fp = fn = 0
            for c in scases:
                pr_raw = (predictions.get(c.id) or {}).get(item) or []
                if isinstance(pr_raw, str):
                    pr_raw = [pr_raw] if pr_raw.strip() else []
                elif not isinstance(pr_raw, list):
                    pr_raw = []
                pred_s = _norm_set(pr_raw)
                gt_s = _norm_set(c.values.get(item, []))
                tp += len(pred_s & gt_s)
                fp += len(pred_s - gt_s)
                fn += len(gt_s - pred_s)
            p = (tp + 1e-12) / (fp + tp + 1e-12)
            r = (tp + 1e-12) / (tp + fn + 1e-12)
            f1 = (2 * p * r) / (p + r + 1e-12)
            rf1, rp, rr = round(f1, 4), round(p, 4), round(r, 4)
            if rf1 == 1.00:
                summary["Fully_correct"] += 1
            elif rp == 1.00 and rr != 0.00:
                summary["Precision_100"] += 1
            elif rr == 1.00 and rp != 0.00:
                summary["Recall_100"] += 1
            elif rr == 0.00:
                summary["Unexecute"] += 1
            elif rp == 0.00:
                summary["Overestimate"] += 1
            else:
                summary["Else"] += 1
            summary["Total_pairs"] += 1
            summary["P"] += p
            summary["R"] += r
            summary["F1"] += f1
            by_domain[domain].append(f1)

    tot = max(1, summary["Total_pairs"])
    return {
        "total_site_attr_pairs": summary["Total_pairs"],
        "P_pct": round(100.0 * summary["P"] / tot, 2),
        "R_pct": round(100.0 * summary["R"] / tot, 2),
        "F1_pct": round(100.0 * summary["F1"] / tot, 2),
        "fully_correct_pct": round(100.0 * summary["Fully_correct"] / tot, 2),
        "unexecute_pct": round(100.0 * summary["Unexecute"] / tot, 2),
        "by_domain_F1_pct": {d: round(100.0 * sum(v) / len(v), 2) for d, v in sorted(by_domain.items())},
    }


def build_equal_evidence_prompt(case: SWDECase, max_chars: int = 38000, max_tokens: int = 3072) -> tuple[str, str]:
    page = parse_html(case.html, case.url)
    non_cookie = [b.bid for b in page.blocks if "cookie" not in b.noise_tags] or [b.bid for b in page.blocks]
    state = _clip_context_for_s2(
        _format_block_state(page, non_cookie, max_chars=max_chars, include_attrs=True),
        case.schema,
        "",
        hard_char_cap=max_chars,
        max_out_tokens=max_tokens,
    )
    sys_prompt = (
        "You are a precise structured web data extractor. "
        "Extract ONLY facts explicitly supported by the page content, tables, attributes, or structured metadata. "
        "Return valid JSON matching the JSON Schema. "
        "Copy strings verbatim from the page without abbreviating. Return [] if a field is absent."
    )
    user_prompt = (
        f"JSON Schema:\n{json.dumps(case.schema, ensure_ascii=False)}\n\n"
        f"Webpage:\n{state}\n\nReturn ONLY valid JSON:"
    )
    return sys_prompt, user_prompt


async def run_openai_compat_direct(
    cases: list[SWDECase],
    prompts_map: dict[str, tuple[str, str]],
    base_url: str,
    api_key: str,
    model: str,
    out_dir: Path,
    concurrency: int,
    use_json_schema: bool,
    reasoning_effort: str = "",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "swde_8000_ckpt.jsonl"
    preds: dict[str, dict[str, list[str]]] = {}
    latencies: list[float] = []
    prompt_toks = comp_toks = reasoning_toks = errors = 0

    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                preds[rec["id"]] = rec["pred"]
                if "elapsed_s" in rec:
                    latencies.append(float(rec["elapsed_s"]))
                prompt_toks += int(rec.get("prompt_tokens", 0))
                comp_toks += int(rec.get("completion_tokens", 0))
                reasoning_toks += int(rec.get("reasoning_tokens", 0))
        print(f"[SWDE-8000 DIRECT] Resuming with {len(preds)}/{len(cases)} cached pages", flush=True)

    rem = [c for c in cases if c.id not in preds]
    sem = asyncio.Semaphore(concurrency)
    wlock = asyncio.Lock()
    done_new = 0
    t_all = time.perf_counter()

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    eps = [e.strip().rstrip("/") for e in base_url.split(",") if e.strip()]
    http_clients = [
        httpx.AsyncClient(
            base_url=ep,
            headers=headers,
            verify=False,
            trust_env=False,
            timeout=httpx.Timeout(180.0, connect=15.0),
            limits=httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency),
        )
        for ep in eps
    ]

    async def handle_one(idx_c: int, c: SWDECase) -> None:
        nonlocal done_new, prompt_toks, comp_toks, reasoning_toks, errors
        if c.id in prompts_map:
            sys_p, usr_p = prompts_map[c.id]
        else:
            sys_p, usr_p = await asyncio.to_thread(build_equal_evidence_prompt, c)

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
            ],
            "max_tokens": 3072 if "qwen" in model.lower() else 4096,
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
                "json_schema": {"name": "extraction", "schema": c.schema, "strict": True},
            }
        else:
            payload["response_format"] = {"type": "json_object"}

        hc = http_clients[idx_c % len(http_clients)]
        ok = False
        pt = ct = rt = 0
        pred: dict[str, list[str]] = {f: [] for f in c.fields}
        t0 = time.perf_counter()
        async with sem:
            for attempt in range(12):
                try:
                    resp = await hc.post("/chat/completions" if eps[0].endswith("/v1") else "/v1/chat/completions", json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 11:
                        ra = float(resp.headers.get("retry-after") or 0.0)
                        await asyncio.sleep(max(ra, min(25.0, 2.0 * (1.55**attempt))) + (0.3 * ((idx_c % 5) + 1)))
                        continue
                    if resp.status_code == 400 and "response_format" in payload:
                        payload["response_format"] = {"type": "json_object"}
                        resp = await hc.post("/chat/completions" if eps[0].endswith("/v1") else "/v1/chat/completions", json=payload)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                    data = resp.json()
                    u = data.get("usage") or {}
                    pt = int(u.get("prompt_tokens") or 0)
                    ct = int(u.get("completion_tokens") or 0)
                    rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    content = data["choices"][0]["message"].get("content") or ""
                    parsed = _coerce_parsed_by_schema(_parse_json_lenient(content), c.schema)
                    for fn in c.fields:
                        v = parsed.get(fn) if isinstance(parsed, dict) else None
                        if isinstance(v, list):
                            pred[fn] = [str(x).strip() for x in v if x is not None and str(x).strip()]
                        elif isinstance(v, (str, int, float)) and str(v).strip():
                            pred[fn] = [str(v).strip()]
                        else:
                            pred[fn] = []
                    ok = True
                    break
                except Exception as exc:
                    if attempt == 11:
                        errors += 1
                        if errors <= 8:
                            print(f"  [DIRECT ERR] {c.id}: {exc}", flush=True)
                    else:
                        await asyncio.sleep(min(20.0, 1.5 * (1.5**attempt)))
        dt = time.perf_counter() - t0
        async with wlock:
            preds[c.id] = pred
            latencies.append(dt)
            prompt_toks += pt
            comp_toks += ct
            reasoning_toks += rt
            if ok:
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(
                        json.dumps(
                            {
                                "id": c.id,
                                "pred": pred,
                                "elapsed_s": round(dt, 3),
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "reasoning_tokens": rt,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            done_new += 1
            if done_new % 200 == 0 or done_new == len(rem):
                el = time.perf_counter() - t_all
                pps = done_new / max(1.0, el)
                print(
                    f"  [SWDE-8000 DIRECT {model}] {len(preds)}/{len(cases)} | {pps:.2f} p/s | "
                    f"elapsed={el/60:.1f}m | errs={errors}",
                    flush=True,
                )

    try:
        await asyncio.gather(*(handle_one(i, c) for i, c in enumerate(rem)))
    finally:
        await asyncio.gather(*(hc.aclose() for hc in http_clients))

    wall = time.perf_counter() - t_all
    return _finalize_swde_8000(
        cases,
        preds,
        latencies,
        wall,
        errors,
        {
            "model": model,
            "mode": "s2_equal_evidence",
            "s1_calls": 0,
            "s2_calls": len(preds),
            "s2_prompt_tokens": prompt_toks,
            "s2_completion_tokens": comp_toks,
            "s2_reasoning_tokens": reasoning_toks,
        },
        out_dir,
    )


def _finalize_swde_8000(
    cases: list[SWDECase],
    preds: dict[str, dict[str, list[str]]],
    latencies: list[float],
    wall: float,
    errors: int,
    usage: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    as_exact_320 = score_autoscraper_official(cases, preds, lowercase=False, exclude_unavailable=False)
    as_lower_320 = score_autoscraper_official(cases, preds, lowercase=True, exclude_unavailable=False)
    as_exact_314 = score_autoscraper_official(cases, preds, lowercase=False, exclude_unavailable=True)
    sigir_pagehit = score_swde(cases, preds, text_matching="whitespace", exclude_unavailable=True)
    lat_s = sorted(latencies)
    cost = float(usage.get("s1_cost_usd", 0.0))
    summary = {
        "benchmark": "swde_official_8000_autoscraper",
        "protocol": "8 domains x 10 sites x sorted first 100 pages = 8,000 pages",
        "cases": len(cases),
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "p50_time_s": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "p95_time_s": round(lat_s[int(len(lat_s) * 0.95)], 3) if lat_s else 0.0,
        "page_errors": errors,
        "cost_usd": round(cost, 6),
        "cost_per_1k_pages_usd": round(cost * 1000.0 / max(1, len(cases)), 4),
        "autoscraper_official_320": as_exact_320,
        "autoscraper_case_insensitive_320": as_lower_320,
        "autoscraper_available_314": as_exact_314,
        "sigir11_page_hit_314": {
            "page_hit_macro_f1_pct": round(sigir_pagehit["page_hit_macro_f1"] * 100.0, 2),
            "value_micro_f1_pct": round(sigir_pagehit["value_micro_f1"] * 100.0, 2),
            "field_set_exact_pct": round(sigir_pagehit["field_set_exact"], 2),
            "page_exact_pct": round(sigir_pagehit["page_exact"], 2),
            "null_accuracy_pct": round(sigir_pagehit["null_accuracy"], 2),
        },
        "usage": usage,
    }
    (out_dir / "swde_8000_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[SWDE-8000 DONE] AutoScraper-F1(320)={as_exact_320['F1_pct']:.2f}% "
        f"(CI-lower={as_lower_320['F1_pct']:.2f}%, 314-avail={as_exact_314['F1_pct']:.2f}%) | "
        f"SIGIR-PageHit(314)={sigir_pagehit['page_hit_macro_f1']*100:.2f}% | "
        f"wall={wall:.1f}s cost=${cost:.4f}",
        flush=True,
    )
    return summary


async def run_rdm_swde_8000(
    cases: list[SWDECase],
    client: Any,
    out_dir: Path,
    concurrency: int,
    seed_ckpt: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "swde_8000_ckpt.jsonl"
    preds: dict[str, dict[str, list[str]]] = {}
    latencies: list[float] = []
    valid_ids = {c.id for c in cases}

    if (not ckpt_path.exists()) and seed_ckpt and seed_ckpt.exists():
        seeded = 0
        with ckpt_path.open("a", encoding="utf-8") as cf:
            for ln in seed_ckpt.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("id") in valid_ids and rec["id"] not in preds:
                    preds[rec["id"]] = rec["pred"]
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seeded += 1
        print(f"[SWDE-8000] Seeded {seeded} overlapping pages from {seed_ckpt}", flush=True)

    if ckpt_path.exists() and not preds:
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("id") in valid_ids:
                    preds[rec["id"]] = rec["pred"]
                    if "elapsed_s" in rec:
                        latencies.append(float(rec["elapsed_s"]))
        print(f"[SWDE-8000 RDM] Resuming with {len(preds)}/{len(cases)} cached pages", flush=True)

    rem = [c for c in cases if c.id not in preds]
    sem = asyncio.Semaphore(concurrency)
    wlock = asyncio.Lock()
    done_new = errors = 0
    t_all = time.perf_counter()

    async def handle(c: SWDECase) -> None:
        nonlocal done_new, errors
        async with sem:
            t0 = time.perf_counter()
            ok = True
            try:
                pred_raw, _ = await extract_rdm_hybrid(
                    client, c.id, c.html, c.url, c.schema, query="", allow_s2_span=False, s1_thinking="off"
                )
                pred = {
                    fn: ([str(x) for x in pred_raw.get(fn, []) if str(x).strip()] if isinstance(pred_raw.get(fn), list) else [])
                    for fn in c.fields
                }
            except Exception as exc:
                ok = False
                errors += 1
                pred = {f: [] for f in c.fields}
                if errors <= 8:
                    print(f"  [SWDE-8000 ERR] {c.id}: {type(exc).__name__}: {exc}", flush=True)
            dt = time.perf_counter() - t0
            async with wlock:
                preds[c.id] = pred
                latencies.append(dt)
                if ok:
                    with ckpt_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps({"id": c.id, "pred": pred, "elapsed_s": round(dt, 3)}, ensure_ascii=False) + "\n")
                done_new += 1
                if done_new % 200 == 0 or done_new == len(rem):
                    u = client.summary()
                    el = time.perf_counter() - t_all
                    pps = done_new / max(1.0, el)
                    print(
                        f"  [SWDE-8000 RDM] {len(preds)}/{len(cases)} | {pps:.2f} p/s | "
                        f"elapsed={el/60:.1f}m | cost=${u.get('s1_cost_usd', 0):.3f} | errs={errors}",
                        flush=True,
                    )

    try:
        await asyncio.gather(*(handle(c) for c in rem))
    finally:
        usage = client.summary()
        await client.close()

    wall = time.perf_counter() - t_all
    return _finalize_swde_8000(cases, preds, latencies, wall, errors, usage, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swde-raw-dir", type=Path, default=Path("/data3/sxh/webextract-models/planb_official_datasets/swde_raw"))
    ap.add_argument("--swde-gt-dir", type=Path, default=Path("/data3/sxh/webextract-models/benchmarks/swde/groundtruth_extracted/groundtruth"))
    ap.add_argument("--pages-per-site", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["rdm", "s2_equal_evidence", "dump_prompts"], default="rdm")
    ap.add_argument("--backend", choices=["vllm", "systemone", "openrouter", "openai_compat"], default="vllm")
    ap.add_argument("--endpoints", default="http://127.0.0.1:18530")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--max-inflight", type=int, default=32)
    ap.add_argument("--batch-window-ms", type=float, default=30.0)
    ap.add_argument("--no-batching", action="store_true")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--use-json-schema", action="store_true")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--prompts-jsonl", type=Path, default=None)
    ap.add_argument("--seed-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    prompts_map: dict[str, tuple[str, str]] = {}
    if args.prompts_jsonl and args.prompts_jsonl.exists() and args.mode == "s2_equal_evidence":
        # Can load lightweight cases directly from prompt bundle when running off-cluster (e.g. LiteLLM)
        cases: list[SWDECase] = []
        for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            prompts_map[r["id"]] = (r["system_prompt"], r["user_prompt"])
            cases.append(
                SWDECase(
                    id=r["id"],
                    domain=r["domain"],
                    site=r["site"],
                    page_stem=r["page_stem"],
                    url=r["url"],
                    html="",
                    html_sha256=r.get("prompt_sha256", ""),
                    fields=r["fields"],
                    schema=r["schema"],
                    values=r["values"],
                )
            )
        print(f"[SWDE-8000] Loaded {len(cases)} pre-built equal-evidence prompts from {args.prompts_jsonl}", flush=True)
    else:
        cases = load_swde_official_8000(args.swde_raw_dir, args.swde_gt_dir, pages_per_site=args.pages_per_site)
        print(f"[SWDE-8000] Loaded {len(cases)} official SWDE pages ({args.pages_per_site} pages/site)", flush=True)

    if args.limit > 0:
        cases = cases[: args.limit]

    if args.mode == "dump_prompts":
        assert args.prompts_jsonl is not None, "--prompts-jsonl required for dump_prompts"
        args.prompts_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.prompts_jsonl.open("w", encoding="utf-8") as pf:
            for idx, c in enumerate(cases):
                sp, up = build_equal_evidence_prompt(c)
                psha = hashlib.sha256((sp + "\n---\n" + up).encode("utf-8")).hexdigest()
                pf.write(
                    json.dumps(
                        {
                            "id": c.id,
                            "domain": c.domain,
                            "site": c.site,
                            "page_stem": c.page_stem,
                            "url": c.url,
                            "fields": c.fields,
                            "schema": c.schema,
                            "values": c.values,
                            "system_prompt": sp,
                            "user_prompt": up,
                            "prompt_sha256": psha,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if (idx + 1) % 500 == 0 or (idx + 1) == len(cases):
                    print(f"  [DUMP-PROMPTS] {idx + 1}/{len(cases)}", flush=True)
        return

    if args.mode == "s2_equal_evidence":
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        asyncio.run(
            run_openai_compat_direct(
                cases=cases,
                prompts_map=prompts_map,
                base_url=args.endpoints,
                api_key=api_key,
                model=args.model,
                out_dir=args.out_dir,
                concurrency=args.concurrency,
                use_json_schema=args.use_json_schema,
                reasoning_effort=args.reasoning_effort,
            )
        )
        return

    eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    if args.backend == "vllm":
        client: Any = DualSystemClient(eps, s2_model=args.model, max_inflight_per_endpoint=args.max_inflight, timeout=180.0)
    elif args.backend == "systemone":
        client = BatchedOpenRouterDecisionClient(
            api_key="",
            model=args.model,
            endpoint_path="/v1/systemone",
            endpoints=eps,
            max_inflight=args.max_inflight,
            timeout=300.0,
            batch_window_ms=args.batch_window_ms,
            disable_batching=args.no_batching,
        )
    elif args.backend == "openrouter":
        or_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not or_key:
            raise RuntimeError("OPENROUTER_API_KEY required for --backend openrouter")
        client = BatchedOpenRouterDecisionClient(
            api_key=or_key,
            model=args.model,
            base_url="https://openrouter.ai/api",
            endpoint_path="/alpha/decisions",
            max_inflight=args.max_inflight,
            timeout=120.0,
            batch_window_ms=args.batch_window_ms,
            max_usd=args.max_usd,
            disable_batching=args.no_batching,
        )
    else:
        raise ValueError(f"Unsupported backend={args.backend} for mode=rdm")

    asyncio.run(
        run_rdm_swde_8000(
            cases=cases,
            client=client,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            seed_ckpt=args.seed_ckpt,
        )
    )


if __name__ == "__main__":
    main()
