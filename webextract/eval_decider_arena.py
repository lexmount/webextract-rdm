"""Unified 3-Benchmark Head-to-Head Evaluation Arena for Decision Models.

Evaluates ANY decision model — either OpenRouter Decisions API (`/api/alpha/decisions`
with transparent state-hash multi-question micro-batching) OR self-hosted vLLM
(`POST /v1/decide` such as autotrust/JEV-27B, autotrust/JEV-35B, or WebExtract-RDM) —
on the exact same RDM extraction engine (`parser.py` + `rdm_extractor.py`) and the
exact same official scorers across 3 benchmarks:

  1. LexBench-Zyte-Product-Extraction (140 pages, Source-Qualified + Original view)
  2. LexBench-SWDE (800 pages / 314 site-field groups, Webstone whitespace scorer)
  3. LiveWeb-IE Official ICLR 2026 (15 sites / 46 groups / 342 queries / 4,690 cached HTMLs,
     exact fixed official GT parser & Table 7 Type I-IV + Overall P/R/F1 scorer)

Features:
  - Transparent state-hash micro-batching for OpenRouter `/api/alpha/decisions`
    (packs concurrent `.decide()` calls sharing the exact same HTML `state` into a
    single `questions: {q0, q1, ...}` request, cutting API cost & latency 3-4x while
    preserving 100% identical RDM extraction logic)
  - Per-page resumable JSONL checkpointing for SWDE & LiveWeb-IE
  - Hard `--max-usd` spend circuit-breaker for OpenRouter runs
  - Records full accuracy, per-page latency (mean/P50/P95), single-call latency,
    token usage, exact API USD spend, and extrapolated cost per 1,000 pages.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html as html_lib
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from webextract.benchmarks import (
    PRODUCT_SCHEMA,
    load_swde,
    load_zyte,
    score_swde,
    score_zyte,
)
from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid

_URL_ATTR_RE = re.compile(
    r"(link|url|uri|href|image|img|photo|poster|thumb|logo|badge|banner|fanart|avatar|icon|pdf|video|youtube)",
    re.I,
)


# =============================================================================
# 1. OpenRouter Batched Decision Client (Drop-in for DualSystemClient.decide)
# =============================================================================
@dataclass
class _PendingDecision:
    kind: str
    question: str
    options: list[str] | None
    future: asyncio.Future[dict[str, Any]]


class BatchedOpenRouterDecisionClient:
    """Async `/api/alpha/decisions` (OpenRouter) or `/v1/systemone` (Wald-26B-A4B) client with state-hash batching."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = "https://openrouter.ai/api",
        endpoint_path: str = "/alpha/decisions",
        endpoints: list[str] | None = None,
        max_inflight: int = 16,
        timeout: float = 90.0,
        max_retries: int = 5,
        batch_window_ms: float = 20.0,
        max_batch_questions: int = 12,
        max_usd: float = 0.0,
        disable_batching: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.endpoint_path = endpoint_path
        self.sem = asyncio.Semaphore(max(1, max_inflight))
        self.max_retries = max(1, max_retries)
        self.batch_window_s = max(0.0, batch_window_ms / 1000.0)
        self.max_batch_questions = max(1, max_batch_questions)
        self.max_usd = float(max_usd)
        self.disable_batching = disable_batching

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
            headers["HTTP-Referer"] = "https://webstone.lexmount.io"
            headers["X-Title"] = "WebExtract-Decider-Arena"

        ep_list = [e.rstrip("/") for e in (endpoints or [self.base_url])]
        self._clients = [
            httpx.AsyncClient(
                base_url=ep,
                timeout=httpx.Timeout(timeout, connect=15.0),
                limits=httpx.Limits(max_connections=max_inflight * 2, max_keepalive_connections=max_inflight),
                headers=headers,
            )
            for ep in ep_list
        ]
        self._client = self._clients[0]

        # Micro-batcher buckets keyed by sha1(state)
        self._buckets: dict[str, tuple[str, list[_PendingDecision]]] = {}
        self._bucket_timers: dict[str, asyncio.TimerHandle] = {}

        # Usage telemetry
        self.s1_calls = 0
        self.api_requests = 0
        self.s1_prompt_tokens = 0
        self.s1_cached_tokens = 0
        self.s1_completion_tokens = 0
        self.s1_cost_usd = 0.0
        self.s1_seconds = 0.0
        self.errors = 0
        self.retries = 0
        self.budget_exceeded = False

    async def close(self) -> None:
        for h in list(self._bucket_timers.values()):
            h.cancel()
        self._bucket_timers.clear()
        await asyncio.gather(*(c.aclose() for c in self._clients))

    def _build_q_spec(self, p: _PendingDecision) -> dict[str, Any]:
        if p.kind == "noul":
            return {"type": "noul", "instructions": p.question}
        if p.kind == "choice":
            if not p.options:
                raise ValueError("kind='choice' requires non-empty options")
            return {
                "type": "choice",
                "instructions": p.question,
                "criteria": {f"opt_{i}": str(opt) for i, opt in enumerate(p.options)},
            }
        raise ValueError(f"Unsupported kind={p.kind!r}")

    def _parse_answer(self, p: _PendingDecision, ans: dict[str, Any], dt: float, data: dict[str, Any]) -> dict[str, Any]:
        if ans.get("type") == "refusal":
            raise RuntimeError(f"Model {self.model} refused: {p.question[:100]}")
        if p.kind == "noul":
            pt = max(0.0, min(1.0, float(ans.get("noul", 0.0))))
            return {
                "kind": "noul",
                "probabilities": [1.0 - pt, pt],
                "noul": pt,
                "confidence": float(ans.get("confidence", max(pt, 1.0 - pt))),
                "elapsed_seconds": dt,
            }
        assert p.options is not None
        n_opts = len(p.options)
        raw_probs = ans.get("probabilities") or {}
        probs = [float(raw_probs.get(f"opt_{i}", 0.0)) for i in range(n_opts)]
        choice_key = str(ans.get("choice") or "")
        choice_idx = 0
        if choice_key.startswith("opt_"):
            try:
                parsed = int(choice_key[4:])
                if 0 <= parsed < n_opts:
                    choice_idx = parsed
            except ValueError:
                pass
        if sum(probs) <= 0.0:
            probs = [0.0] * n_opts
            probs[choice_idx] = 1.0
        elif choice_key == "":
            choice_idx = max(range(n_opts), key=lambda i: probs[i])
        return {
            "kind": "choice",
            "choice_index": choice_idx,
            "choice": p.options[choice_idx],
            "probabilities": probs,
            "confidence": float(ans.get("confidence", probs[choice_idx])),
            "elapsed_seconds": dt,
        }

    async def _post_batch(self, state: str, items: list[_PendingDecision]) -> None:
        if self.max_usd > 0 and self.s1_cost_usd >= self.max_usd:
            self.budget_exceeded = True
            err = RuntimeError(f"Budget cap reached: ${self.s1_cost_usd:.3f} >= ${self.max_usd:.3f}")
            for it in items:
                if not it.future.done():
                    it.future.set_exception(err)
            return

        questions = {f"q{i}": self._build_q_spec(it) for i, it in enumerate(items)}
        payload = {"model": self.model, "state": state, "questions": questions}
        # Sticky route by state hash across local replicas (maximizes vLLM prefix caching for Wald!)
        cidx = int(hashlib.md5(state.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % len(self._clients)
        http_client = self._clients[cidx]

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                async with self.sem:
                    resp = await http_client.post(self.endpoint_path, json=payload)
                dt = time.perf_counter() - t0
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    self.retries += 1
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:220]}")
                    backoff = min(12.0, (1.2 if resp.status_code == 429 else 0.6) * (2**attempt))
                    await asyncio.sleep(backoff)
                    continue
                if resp.status_code != 200:
                    # If multi-question batch triggered 400 (e.g. context/question limit), split into singletons
                    if resp.status_code == 400 and len(items) > 1:
                        await asyncio.gather(*(self._post_batch(state, [it]) for it in items))
                        return
                    self.errors += len(items)
                    err = RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:350]}")
                    for it in items:
                        if not it.future.done():
                            it.future.set_exception(err)
                    return

                data = resp.json()
                usage = data.get("usage") or {}
                self.api_requests += 1
                self.s1_calls += len(items)
                self.s1_seconds += dt
                self.s1_prompt_tokens += int(usage.get("input_tokens") or 0)
                self.s1_cached_tokens += int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
                self.s1_completion_tokens += int(usage.get("output_tokens") or 0)
                self.s1_cost_usd += float(usage.get("cost") or 0.0)

                answers = data.get("answers") or {}
                for i, it in enumerate(items):
                    if it.future.done():
                        continue
                    try:
                        parsed = self._parse_answer(it, answers.get(f"q{i}") or {}, dt, data)
                        it.future.set_result(parsed)
                    except Exception as exc:
                        self.errors += 1
                        it.future.set_exception(exc)
                return
            except httpx.TransportError as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    self.retries += 1
                    await asyncio.sleep(min(8.0, 0.8 * (2**attempt)))
                    continue
                break
            except Exception as exc:
                last_err = exc
                break

        self.errors += len(items)
        err = last_err or RuntimeError("OpenRouter batch failed")
        for it in items:
            if not it.future.done():
                it.future.set_exception(err)

    def _flush_bucket(self, key: str) -> None:
        handle = self._bucket_timers.pop(key, None)
        if handle is not None:
            handle.cancel()
        bucket = self._buckets.pop(key, None)
        if not bucket:
            return
        state, items = bucket
        asyncio.create_task(self._post_batch(state, items))

    async def decide(
        self,
        page_key: str,
        *,
        kind: str,
        state: str,
        question: str,
        options: list[str] | None = None,
        strategy: str = "auto",
        thinking: str = "off",
        threshold: float | None = None,
    ) -> dict[str, Any]:
        del page_key, strategy, thinking, threshold
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        pending = _PendingDecision(kind=kind, question=question, options=options, future=fut)

        if self.disable_batching or self.batch_window_s <= 0:
            await self._post_batch(state, [pending])
            return await fut

        key = hashlib.sha1(state.encode("utf-8", errors="ignore")).hexdigest()
        if key not in self._buckets:
            self._buckets[key] = (state, [pending])
            self._bucket_timers[key] = loop.call_later(self.batch_window_s, self._flush_bucket, key)
        else:
            self._buckets[key][1].append(pending)
            if len(self._buckets[key][1]) >= self.max_batch_questions:
                self._flush_bucket(key)
        return await fut

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "s1_calls": self.s1_calls,
            "api_requests": self.api_requests,
            "batch_ratio": round(self.s1_calls / max(1, self.api_requests), 2),
            "s1_prompt_tokens": self.s1_prompt_tokens,
            "s1_cached_tokens": self.s1_cached_tokens,
            "s1_completion_tokens": self.s1_completion_tokens,
            "s1_cost_usd": round(self.s1_cost_usd, 6),
            "s1_seconds": round(self.s1_seconds, 2),
            "avg_api_req_s": round(self.s1_seconds / max(1, self.api_requests), 3),
            "errors": self.errors,
            "retries": self.retries,
            "budget_exceeded": self.budget_exceeded,
        }


# =============================================================================
# 2. Fixed Official LiveWeb-IE GT Parser & Scorer (100% Parity with Qwen4)
# =============================================================================
def _parse_gt_file_fixed(p: Path) -> dict[str, list[str]]:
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


def _norm_val_fixed(v: str, is_url: bool, page_url: str) -> str:
    s = html_lib.unescape(str(v or "")).replace("\xa0", " ").strip()
    if not s:
        return ""
    if is_url:
        try:
            abs_u = urljoin(page_url, s)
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


# =============================================================================
# 3. Benchmark Runners (Zyte-140, SWDE-800, LiveWeb-IE Official 15-site)
# =============================================================================
async def run_zyte(client: Any, zyte_dir: Path, concurrency: int, out_dir: Path, limit: int = 0) -> dict[str, Any]:
    cases = load_zyte(zyte_dir)
    if limit > 0:
        cases = cases[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    preds: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    errors = 0

    async def handle(c: Any) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                pred, _ = await extract_rdm_hybrid(
                    client, c.id, c.html, c.url, PRODUCT_SCHEMA, allow_s2_span=False, s1_thinking="off"
                )
            except Exception as e:
                errors += 1
                pred = {"price": None, "sku": None, "availability": None}
                if errors <= 5:
                    print(f"  [ZYTE ERR] {c.id}: {type(e).__name__}: {e}", flush=True)
            latencies.append(time.perf_counter() - t0)
            preds[c.id] = pred

    t_all = time.perf_counter()
    await asyncio.gather(*(handle(c) for c in cases))
    wall = time.perf_counter() - t_all

    score_sq = score_zyte(cases, preds, view="source_qualified")
    score_orig = score_zyte(cases, preds, view="original")
    lat_s = sorted(latencies)
    usage = client.summary()
    cost = float(usage.get("s1_cost_usd", 0.0))
    summary = {
        "benchmark": "zyte",
        "cases": len(cases),
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "p50_time_s": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "p95_time_s": round(lat_s[int(len(lat_s) * 0.95)], 3) if lat_s else 0.0,
        "page_errors": errors,
        "cost_usd": round(cost, 6),
        "cost_per_1k_pages_usd": round(cost * 1000.0 / max(1, len(cases)), 4),
        "source_qualified": {k: v for k, v in score_sq.items() if k != "errors"},
        "original": {k: v for k, v in score_orig.items() if k != "errors"},
        "usage": usage,
    }
    (out_dir / "zyte_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "zyte_preds.json").write_text(json.dumps(preds, indent=2, ensure_ascii=False))
    print(
        f"[ZYTE DONE] SQ={score_sq['page_exact']:.2f}% ({score_sq['page_exact_count']}/{len(cases)}) | "
        f"Price={score_sq['price_f1']*100:.1f} SKU={score_sq['sku_f1']*100:.1f} Stock={score_sq['stock_f1']*100:.1f} "
        f"OOS={score_sq['out_of_stock_f1']*100:.1f} Null={score_sq['null_count']} | "
        f"mean={summary['mean_time_s']}s wall={wall:.1f}s cost=${cost:.4f}",
        flush=True,
    )
    return summary


async def run_swde(
    client: Any,
    inputs_jsonl: Path,
    gt_root: Path,
    concurrency: int,
    out_dir: Path,
    limit: int = 0,
) -> dict[str, Any]:
    cases = load_swde(inputs_jsonl, gt_root)
    if limit > 0:
        cases = cases[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "swde_ckpt.jsonl"
    preds: dict[str, dict[str, list[str]]] = {}
    latencies: list[float] = []

    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                preds[rec["id"]] = rec["pred"]
                if "elapsed_s" in rec:
                    latencies.append(float(rec["elapsed_s"]))
        print(f"[SWDE] Resuming with {len(preds)}/{len(cases)} cached pages", flush=True)

    rem = [c for c in cases if c.id not in preds]
    sem = asyncio.Semaphore(concurrency)
    wlock = asyncio.Lock()
    done_new = 0
    errors = 0
    t_all = time.perf_counter()

    async def handle(c: Any) -> None:
        nonlocal done_new, errors
        async with sem:
            t0 = time.perf_counter()
            ok = True
            try:
                pred, _ = await extract_rdm_hybrid(
                    client, c.id, c.html, c.url, c.schema, allow_s2_span=False, s1_thinking="off"
                )
            except Exception as e:
                ok = False
                errors += 1
                pred = {f: [] for f in c.fields}
                if errors <= 5:
                    print(f"  [SWDE ERR] {c.id}: {type(e).__name__}: {e}", flush=True)
            dt = time.perf_counter() - t0
            async with wlock:
                preds[c.id] = pred
                latencies.append(dt)
                if ok:
                    with ckpt_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps({"id": c.id, "pred": pred, "elapsed_s": round(dt, 3)}, ensure_ascii=False) + "\n")
                done_new += 1
                if done_new % 80 == 0 or done_new == len(rem):
                    u = client.summary()
                    print(
                        f"  [SWDE] {len(preds)}/{len(cases)} | avg={sum(latencies)/len(latencies):.2f}s/p | "
                        f"elapsed={(time.perf_counter()-t_all)/60:.1f}m | cost=${u.get('s1_cost_usd',0):.3f} | errs={errors}",
                        flush=True,
                    )

    await asyncio.gather(*(handle(c) for c in rem))
    wall = time.perf_counter() - t_all

    sc_ws = score_swde(cases, preds, text_matching="whitespace", exclude_unavailable=True)
    lat_s = sorted(latencies)
    usage = client.summary()
    cost = float(usage.get("s1_cost_usd", 0.0))
    summary = {
        "benchmark": "swde",
        "cases": len(cases),
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "p50_time_s": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "p95_time_s": round(lat_s[int(len(lat_s) * 0.95)], 3) if lat_s else 0.0,
        "page_errors": errors,
        "cost_usd": round(cost, 6),
        "cost_per_1k_pages_usd": round(cost * 1000.0 / max(1, len(cases)), 4),
        "scores": sc_ws,
        "usage": usage,
    }
    (out_dir / "swde_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out_dir / "swde_preds.json").write_text(json.dumps(preds, indent=2, ensure_ascii=False))
    print(
        f"[SWDE DONE] PageHit={sc_ws['page_hit_macro_f1']*100:.2f}% Micro={sc_ws['value_micro_f1']*100:.2f}% "
        f"FieldSet={sc_ws['field_set_exact']:.2f}% FullPage={sc_ws['page_exact']:.2f}% ({sc_ws['page_exact_count']}) "
        f"Null={sc_ws['null_count']} | mean={summary['mean_time_s']}s wall={wall:.1f}s cost=${cost:.4f}",
        flush=True,
    )
    return summary


async def run_liveweb(
    client: Any,
    repo_root: Path,
    cache_dir: Path,
    concurrency: int,
    out_dir: Path,
) -> dict[str, Any]:
    ds: dict[str, list[dict[str, Any]]] = json.loads((repo_root / "dataset.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "liveweb_pages_ckpt.jsonl"

    group_urls_map: dict[tuple[str, str], list[str]] = {}
    group_attr_meta: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    gt_cache: dict[str, dict[str, list[str]]] = {}
    queries: list[dict[str, Any]] = []

    for site_key, items in ds.items():
        gp_path = repo_root / site_key / "group" / "group.jsonl"
        site_groups: dict[str, list[str]] = {}
        if gp_path.exists():
            for ln in gp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.strip():
                    for gid, gval in json.loads(ln).items():
                        site_groups[gid] = list(gval.get("group_url") or [])
        for it in items:
            gid = it["group_id"]
            qtype = it["type"]
            is_multi = qtype in ("type_3", "type_4")  # Type III & IV are multi-value per LiveWeb-IE §3.1 & ground truth
            urls = site_groups.get(gid, [])
            attr_gt: dict[str, dict[str, list[str]]] = {}
            for attr, relp in it["label"].items():
                if relp not in gt_cache:
                    gt_cache[relp] = _parse_gt_file_fixed(repo_root / relp.lstrip("./"))
                attr_gt[attr] = gt_cache[relp]
                if not urls:
                    urls = list(gt_cache[relp].keys())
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
            group_urls_map[(site_key, gid)] = urls
            queries.append({**it, "site_key": site_key, "eval_urls": urls, "attr_gt": attr_gt})

    done_preds: dict[tuple[str, str, str], dict[str, list[str]]] = {}
    latencies: list[float] = []
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_preds[(rec["site"], rec["gid"], rec["url"])] = rec["pred"]
                if "elapsed_s" in rec and rec["elapsed_s"] > 0:
                    latencies.append(float(rec["elapsed_s"]))
        print(f"[LIVEWEB] Resuming with {len(done_preds)} cached page extractions", flush=True)

    tasks: list[tuple[str, str, str]] = []
    for (site_key, gid), urls in sorted(group_urls_map.items()):
        for u in urls:
            if (site_key, gid, u) not in done_preds:
                tasks.append((site_key, gid, u))

    print(f"[LIVEWEB] Remaining page-group extractions: {len(tasks)}", flush=True)
    sem = asyncio.Semaphore(concurrency)
    wlock = asyncio.Lock()
    done_new = 0
    errors = 0
    t_all = time.perf_counter()

    async def extract_one(site_key: str, gid: str, url: str) -> None:
        nonlocal done_new, errors
        attrs_meta = group_attr_meta[(site_key, gid)]
        cp = _url_cache_path(cache_dir, url)
        raw_html = cp.read_text(encoding="utf-8", errors="ignore") if cp.exists() else ""
        pred: dict[str, list[str]] = {a: [] for a in attrs_meta}
        dt = 0.0
        ok = True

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
                t0 = time.perf_counter()
                try:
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
                except Exception as e:
                    ok = False
                    errors += 1
                    if errors <= 5:
                        print(f"  [LIVEWEB ERR] {site_key}/{gid}: {type(e).__name__}: {e}", flush=True)
                dt = time.perf_counter() - t0

        async with wlock:
            done_preds[(site_key, gid, url)] = pred
            if dt > 0:
                latencies.append(dt)
            if ok:
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(
                        json.dumps({"site": site_key, "gid": gid, "url": url, "pred": pred, "elapsed_s": round(dt, 3)}, ensure_ascii=False)
                        + "\n"
                    )
            done_new += 1
            if done_new % 250 == 0 or done_new == len(tasks):
                u = client.summary()
                el = time.perf_counter() - t_all
                pps = done_new / max(1.0, el)
                eta = (len(tasks) - done_new) / max(0.01, pps) / 60.0
                print(
                    f"  [LIVEWEB] {done_new}/{len(tasks)} | {pps:.2f} p/s | el={el/60:.1f}m ETA={eta:.1f}m | "
                    f"cost=${u.get('s1_cost_usd',0):.3f} | errs={errors}",
                    flush=True,
                )

    await asyncio.gather(*(extract_one(*t) for t in tasks))
    wall = time.perf_counter() - t_all

    def has_html(url: str) -> bool:
        cp = _url_cache_path(cache_dir, url)
        return cp.exists() and cp.stat().st_size > 100

    # Exact fixed official ICLR 2026 scoring
    type_metrics: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    type_fetched: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    site_metrics: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    all_metrics: list[tuple[float, float, float]] = []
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
                gt_vals = {_norm_val_fixed(x, is_url, u) for x in gt_map.get(u, [])}
                gt_vals.discard("")
                pr_raw = done_preds.get((sk, gid, u), {}).get(attr, [])
                pr_vals = {_norm_val_fixed(x, is_url, u) for x in pr_raw}
                pr_vals.discard("")
                t_u = len(pr_vals & gt_vals)
                f_p = len(pr_vals - gt_vals)
                f_n = len(gt_vals - pr_vals)
                tp += t_u; fp += f_p; fn += f_n
                if has_html(u):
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
            m_ok = (sum(q_ps_ok) / len(q_ps_ok), sum(q_rs_ok) / len(q_rs_ok), sum(q_f1s_ok) / len(q_f1s_ok))
            fetched_only_metrics.append(m_ok)
            type_fetched[qtype].append(m_ok)

    def agg(lst: list[tuple[float, float, float]]) -> dict[str, Any]:
        n = max(1, len(lst))
        return {
            "n": len(lst),
            "P": round(100.0 * sum(x[0] for x in lst) / n, 2),
            "R": round(100.0 * sum(x[1] for x in lst) / n, 2),
            "F1": round(100.0 * sum(x[2] for x in lst) / n, 2),
        }

    lat_s = sorted(latencies)
    usage = client.summary()
    cost = float(usage.get("s1_cost_usd", 0.0))
    n_html_pages = max(1, len(latencies))
    summary = {
        "benchmark": "liveweb_ie_official_fixed_gt",
        "sites": len(ds),
        "queries": len(queries),
        "html_pages_extracted": len(latencies),
        "wall_seconds": round(wall, 2),
        "mean_time_s": round(sum(latencies) / n_html_pages, 3) if latencies else 0.0,
        "p50_time_s": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "p95_time_s": round(lat_s[int(len(lat_s) * 0.95)], 3) if lat_s else 0.0,
        "page_errors": errors,
        "cost_usd": round(cost, 6),
        "cost_per_1k_pages_usd": round(cost * 1000.0 / n_html_pages, 4),
        "overall_all_15_sites": agg(all_metrics),
        "overall_14_live_reachable_sites": agg(fetched_only_metrics),
        "by_type_all_15": {k: agg(v) for k, v in sorted(type_metrics.items())},
        "by_type_14_live": {k: agg(v) for k, v in sorted(type_fetched.items())},
        "by_site": {k: agg(v) for k, v in sorted(site_metrics.items())},
        "usage": usage,
    }
    (out_dir / "liveweb_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[LIVEWEB DONE] All15={summary['overall_all_15_sites']['F1']:.2f}% | "
        f"14Reach={summary['overall_14_live_reachable_sites']['F1']:.2f}% | "
        f"T1={summary['by_type_all_15'].get('type_1',{}).get('F1')} "
        f"T2={summary['by_type_all_15'].get('type_2',{}).get('F1')} "
        f"T3={summary['by_type_all_15'].get('type_3',{}).get('F1')} "
        f"T4={summary['by_type_all_15'].get('type_4',{}).get('F1')} | "
        f"mean={summary['mean_time_s']}s wall={wall/60:.1f}m cost=${cost:.4f}",
        flush=True,
    )
    return summary


async def run_latency_probe_c1(client: Any, zyte_dir: Path, out_dir: Path, n_pages: int = 12) -> dict[str, Any]:
    """Serial (c=1) latency probe on 12 real Zyte-140 pages for fair unqueued latency comparison."""
    cases = load_zyte(zyte_dir)[:n_pages]
    lats: list[float] = []
    for c in cases:
        t0 = time.perf_counter()
        try:
            await extract_rdm_hybrid(
                client, f"probe_{c.id}", c.html, c.url, PRODUCT_SCHEMA, allow_s2_span=False, s1_thinking="off"
            )
            lats.append(time.perf_counter() - t0)
        except Exception as e:
            print(f"  [PROBE ERR] {c.id}: {e}", flush=True)
    lat_s = sorted(lats)
    res = {
        "n_pages": len(lats),
        "c1_mean_s": round(sum(lats) / max(1, len(lats)), 3),
        "c1_p50_s": round(lat_s[len(lat_s) // 2], 3) if lat_s else 0.0,
        "c1_p95_s": round(lat_s[int(len(lat_s) * 0.95)], 3) if lat_s else 0.0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latency_c1_probe.json").write_text(json.dumps(res, indent=2))
    print(f"[C=1 PROBE] n={res['n_pages']} mean={res['c1_mean_s']}s p50={res['c1_p50_s']}s p95={res['c1_p95_s']}s", flush=True)
    return res


def _build_client(args: argparse.Namespace) -> Any:
    if args.backend == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is required")
        return BatchedOpenRouterDecisionClient(
            api_key=api_key,
            model=args.model,
            max_inflight=args.max_inflight,
            batch_window_ms=args.batch_window_ms,
            max_batch_questions=args.max_batch_questions,
            max_usd=args.max_usd,
            disable_batching=args.no_batching,
        )
    if args.backend == "systemone":
        eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
        return BatchedOpenRouterDecisionClient(
            api_key="",
            model=args.model,
            endpoint_path="/v1/systemone",
            endpoints=eps,
            max_inflight=args.max_inflight,
            timeout=300.0,
            batch_window_ms=args.batch_window_ms,
            max_batch_questions=args.max_batch_questions,
            disable_batching=args.no_batching,
        )
    eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    return DualSystemClient(
        eps,
        s2_model=args.model,
        max_inflight_per_endpoint=args.max_inflight,
        timeout=300.0,
    )


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    benches = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    base = Path(args.data_root)

    for b in benches:
        client = _build_client(args)
        try:
            if b == "probe":
                await run_latency_probe_c1(client, base / "benchmarks/zyte/extracted", out_dir, n_pages=12)
            elif b == "zyte":
                await run_zyte(client, base / "benchmarks/zyte/extracted", args.concurrency, out_dir, limit=args.limit)
            elif b == "swde":
                await run_swde(
                    client,
                    base / "benchmarks/swde/inputs.jsonl",
                    base / "benchmarks/swde/groundtruth_extracted/groundtruth",
                    args.concurrency,
                    out_dir,
                    limit=args.limit,
                )
            elif b == "liveweb":
                await run_liveweb(
                    client,
                    base / "planb_official_datasets/LiveWeb-IE/LiveWeb_IE",
                    base / "planb_official_datasets/liveweb_live_cache",
                    args.concurrency,
                    out_dir,
                )
            else:
                raise ValueError(f"Unknown benchmark: {b}")
        finally:
            await client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified 3-Benchmark Decider Arena Evaluator")
    ap.add_argument("--backend", choices=["openrouter", "vllm", "systemone"], required=True)
    ap.add_argument("--model", required=True, help="OpenRouter model ID or vLLM served model name")
    ap.add_argument("--endpoints", default="", help="Comma-separated vLLM URLs (when backend=vllm)")
    ap.add_argument("--benchmarks", default="probe,zyte,swde,liveweb")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--max-inflight", type=int, default=24)
    ap.add_argument("--batch-window-ms", type=float, default=25.0)
    ap.add_argument("--max-batch-questions", type=int, default=12)
    ap.add_argument("--max-usd", type=float, default=0.0, help="Hard USD budget stop per benchmark (0=unlimited)")
    ap.add_argument("--no-batching", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
