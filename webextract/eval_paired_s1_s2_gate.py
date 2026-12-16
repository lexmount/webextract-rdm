"""Route A External Benchmark Same-Query Dual-Path Paired System-1 <-> System-2 Evaluation.

Evaluates on `ScrapeGraphAI-100k` (`arXiv:2602.15189`, Apache-2.0, `human_eval` 100 human-verified rows
and `test` 2,808 official test rows) using the upstream `ScrapeGraphAI/scrapegraph-100k-paper`
`modelling/metrics.py` (`is_valid_json`, `is_schema_compliant`, `key_f1`, `value_score`, `overall_bleu`).

Supports 3 execution modes on identical rendered HTML inputs:
  1. `--mode paired_dual`:
       Runs `extract_rdm_hybrid(..., unlock_flat_span_gate=True, s2_gate_mode="paired_dual")`.
       For every flat schema (`route="eligible"`), computes upstream block selection (`shared_state`)
       and unrounded `p_span` ONCE, then executes BOTH Arm S1 (`solve_field` + `refine_span_s1` + GFM)
       AND Arm S2 (`generate_s2` Guided-JSON) over the exact same `shared_state`.
       For nested schemas (`route="fixed_s2"`), runs RDM container focusing + S2 once.
  2. `--mode s2_equal_evidence`:
       Equal-Evidence 4-channel Direct JSON Generation (`include_attrs=True`, `max_chars=38000`,
       `max_tokens=3072`, `temperature=0.0`) on Unfinetuned Base Qwen4-35B-A3B or external general
       LLMs (`deepseek-v4.1-flash`), supporting byte-identical prompt export/replay.
  3. `--mode dump_prompts`:
       Exports byte-identical Equal-Evidence prompts JSONL for cross-model direct generation parity.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import httpx
import markdown
import pyarrow.parquet as pq

from webextract.client import DualSystemClient
from webextract.parser import parse_html
from webextract.rdm_extractor import (
    _clip_context_for_s2,
    _coerce_parsed_by_schema,
    _deref_json_schema,
    _format_block_state,
    _parse_json_lenient,
    extract_rdm_hybrid,
)

# ---------------------------------------------------------------------------
# Upstream ScrapeGraphAI-100k Official Scorer (`modelling/metrics.py` parity)
# ---------------------------------------------------------------------------

try:
    import jsonschema_rs as _js_rs
except ImportError:
    _js_rs = None

try:
    import jsonschema as _py_jsonschema
except ImportError:
    _py_jsonschema = None

try:
    import sacrebleu as _sacrebleu
except ImportError:
    _sacrebleu = None

EMPTY_DICT_SENTINEL = object()


def _fulfills_schema(schema: dict, obj: Any) -> tuple[bool, str]:
    if _js_rs is not None:
        try:
            _js_rs.validate(schema, obj)
            return True, "all good"
        except Exception as exc:
            return False, str(exc)
    if _py_jsonschema is not None:
        try:
            _py_jsonschema.validate(instance=obj, schema=schema)
            return True, "all good"
        except Exception as exc:
            return False, str(exc)
    return isinstance(obj, (dict, list)), "fallback_type_only"


def _flatten_list(lst: list, parent_key: str, sep: str = ".") -> dict:
    items: list[tuple[str, Any]] = []
    has_dict_items = any(isinstance(item, dict) for item in lst)
    if has_dict_items:
        all_flattened: list[dict] = []
        for item in lst:
            if isinstance(item, dict):
                all_flattened.append(_flatten_dict(item, f"{parent_key}[*]", sep))
            elif isinstance(item, list):
                all_flattened.append(_flatten_list(item, f"{parent_key}[*]", sep))
        merged: dict[str, list] = {}
        for flat in all_flattened:
            for k, v in flat.items():
                merged.setdefault(k, []).append(v)
        for k, vals in merged.items():
            items.append((k, vals))
    else:
        items.append((parent_key, lst))
    return dict(items)


def _flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        escaped_k = str(k).replace("\\", "\\\\").replace(".", "\\.")
        new_key = f"{parent_key}{sep}{escaped_k}" if parent_key else escaped_k
        if isinstance(v, dict):
            if len(v) == 0:
                items.append((new_key, EMPTY_DICT_SENTINEL))
            else:
                items.extend(_flatten_dict(v, new_key, sep).items())
        elif isinstance(v, list):
            items.extend(_flatten_list(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def _sentence_bleu_01(pred_s: str, true_s: str) -> float:
    if _sacrebleu is not None:
        return _sacrebleu.sentence_bleu(pred_s, [true_s]).score / 100.0
    return 1.0 if pred_s.strip() == true_s.strip() else 0.0


def _compare_values(pred_val: Any, true_val: Any) -> float:
    if true_val is EMPTY_DICT_SENTINEL:
        return 1.0 if pred_val is EMPTY_DICT_SENTINEL else 0.0
    if true_val is None:
        return 1.0 if pred_val is None else 0.0
    if isinstance(true_val, bool):
        return 1.0 if (isinstance(pred_val, bool) and pred_val == true_val) else 0.0
    if isinstance(true_val, (int, float)) and not isinstance(true_val, bool):
        if isinstance(pred_val, bool) or not isinstance(pred_val, (int, float)):
            return 0.0
        if isinstance(true_val, float) or isinstance(pred_val, float):
            return 1.0 if math.isclose(float(pred_val), float(true_val), rel_tol=1e-9, abs_tol=1e-12) else 0.0
        return 1.0 if pred_val == true_val else 0.0
    if isinstance(true_val, list):
        if not isinstance(pred_val, list):
            return 0.0
        try:
            return 1.0 if Counter(pred_val) == Counter(true_val) else 0.0
        except TypeError:
            try:
                return 1.0 if sorted(pred_val, key=str) == sorted(true_val, key=str) else 0.0
            except TypeError:
                return 1.0 if pred_val == true_val else 0.0
    if isinstance(true_val, str):
        if pred_val is None:
            return 0.0
        if not isinstance(pred_val, str):
            pred_val = str(pred_val)
        if not true_val and not pred_val:
            return 1.0
        if not true_val or not pred_val:
            return 0.0
        return _sentence_bleu_01(pred_val, true_val)
    return 1.0 if pred_val == true_val else 0.0


def score_sgai_item(pred_obj: Any, schema_obj: dict[str, Any], gt_obj: Any) -> dict[str, float]:
    """Exact ScrapeGraphAI-100k `run_all` metric on a parsed JSON object."""
    if pred_obj is None:
        return {
            "is_valid_json": 0.0,
            "is_schema_compliant": 0.0,
            "key_precision": 0.0,
            "key_recall": 0.0,
            "key_f1": 0.0,
            "value_score": 0.0,
            "overall_bleu": 0.0,
        }
    try:
        pred_str = json.dumps(pred_obj, ensure_ascii=False, sort_keys=True)
    except Exception:
        return {
            "is_valid_json": 0.0,
            "is_schema_compliant": 0.0,
            "key_precision": 0.0,
            "key_recall": 0.0,
            "key_f1": 0.0,
            "value_score": 0.0,
            "overall_bleu": 0.0,
        }
    compliant, _ = _fulfills_schema(schema_obj, pred_obj)
    p_norm = {"[root]": pred_obj} if isinstance(pred_obj, list) else (pred_obj if isinstance(pred_obj, dict) else {})
    t_norm = {"[root]": gt_obj} if isinstance(gt_obj, list) else (gt_obj if isinstance(gt_obj, dict) else {})

    flat_pred = _flatten_dict(p_norm)
    flat_true = _flatten_dict(t_norm)
    pred_keys = set(flat_pred.keys())
    true_keys = set(flat_true.keys())
    common = pred_keys & true_keys

    kp = (len(common) / len(pred_keys)) if pred_keys else (0.0 if true_keys else 1.0)
    kr = (len(common) / len(true_keys)) if true_keys else (1.0 if not pred_keys else 0.0)
    kf1 = (2 * kp * kr / (kp + kr)) if (kp + kr) > 0 else 0.0

    if true_keys:
        v_scores = [(_compare_values(flat_pred[k], flat_true[k]) if k in flat_pred else 0.0) for k in true_keys]
        vs = sum(v_scores) / len(v_scores)
    else:
        vs = 1.0 if not pred_keys else 0.0

    true_str = json.dumps(t_norm, ensure_ascii=False, sort_keys=True)
    p_norm_str = json.dumps(p_norm, ensure_ascii=False, sort_keys=True)
    obleu = _sentence_bleu_01(p_norm_str, true_str) if (p_norm_str and true_str) else (1.0 if p_norm_str == true_str else 0.0)

    return {
        "is_valid_json": 1.0,
        "is_schema_compliant": float(compliant),
        "key_precision": kp,
        "key_recall": kr,
        "key_f1": kf1,
        "value_score": vs,
        "overall_bleu": obleu,
    }


def render_markdown_to_html(md_text: str) -> str:
    body = markdown.markdown(md_text or "", extensions=["tables", "fenced_code", "sane_lists"])
    return f"<!DOCTYPE html><html><body>{body}</body></html>"


SGAI_QUERY = (
    "Extract data from the page content strictly according to the JSON Schema. "
    "Copy values verbatim when present in the page, and use null (or empty array) when not supported by the page."
)


def build_equal_evidence_sgai_prompt(html_doc: str, url: str, schema_obj: dict[str, Any]) -> tuple[str, str]:
    page = parse_html(html_doc, url)
    non_cookie = [b.bid for b in page.blocks if "cookie" not in b.noise_tags] or [b.bid for b in page.blocks]
    state = _clip_context_for_s2(
        _format_block_state(page, non_cookie, max_chars=38000, include_attrs=True),
        schema_obj,
        SGAI_QUERY,
        hard_char_cap=38000,
        max_out_tokens=3072,
    )
    sys_prompt = (
        "You are a precise structured web data extractor. "
        "Extract ONLY facts explicitly supported by the page content, tables, attributes, or structured metadata. "
        "Return valid JSON matching the JSON Schema. "
        "Copy strings verbatim from the page without abbreviating. Return null or [] if a field is absent."
    )
    user_prompt = (
        f"Task instruction:\n{SGAI_QUERY}\n\n"
        f"JSON Schema:\n{json.dumps(schema_obj, ensure_ascii=False)}\n\n"
        f"Webpage:\n{state}\n\nReturn ONLY valid JSON:"
    )
    return sys_prompt, user_prompt


def _bootstrap_ci_diff(diffs: list[float], draws: int = 10000, seed: int = 1211) -> list[float]:
    if len(diffs) < 2:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(diffs)
    means: list[float] = []
    for _ in range(draws):
        s = sum(rng.choices(diffs, k=n)) / n
        means.append(s)
    means.sort()
    lo = means[round((draws - 1) * 0.025)]
    hi = means[round((draws - 1) * 0.975)]
    return [round(lo, 4), round(hi, 4)]


def analyze_paired_records(records: list[dict[str, Any]], out_dir: Path, threshold: float = 0.15) -> dict[str, Any]:
    """Compute full 6-policy comparison, Pareto threshold curve, paired bootstrap CIs, and paired_gate.py CSV."""
    n = len(records)
    elig_idxs = [i for i, r in enumerate(records) if r["route"] == "eligible"]
    fixed_idxs = [i for i, r in enumerate(records) if r["route"] != "eligible"]

    def _agg_policy(pick_s2_fn) -> dict[str, Any]:
        vs_list, kf1_list, comp_list, s2_cnt = [], [], [], 0
        s2_elig_cnt = 0
        tot_s2_toks = 0
        tot_lat = 0.0
        for r in records:
            if r["route"] != "eligible":
                use_s2 = True
            else:
                use_s2 = bool(pick_s2_fn(r))
                if use_s2:
                    s2_elig_cnt += 1
            if use_s2:
                m = r["s2_metrics"]
                s2_cnt += 1
                tot_s2_toks += int(r.get("s2_prompt_tokens", 0)) + int(r.get("s2_completion_tokens", 0))
                tot_lat += float(r.get("s2_latency_s", r.get("elapsed_s", 0.0)))
            else:
                m = r["s1_metrics"]
                tot_lat += float(r.get("s1_latency_s", r.get("elapsed_s", 0.0)))
            vs_list.append(100.0 * float(m["value_score"]))
            kf1_list.append(100.0 * float(m["key_f1"]))
            comp_list.append(100.0 * float(m["is_schema_compliant"]))
        return {
            "value_score_pct": round(sum(vs_list) / max(1, n), 2),
            "key_f1_pct": round(sum(kf1_list) / max(1, n), 2),
            "schema_compliant_pct": round(sum(comp_list) / max(1, n), 2),
            "s2_calls_all": s2_cnt,
            "s2_rate_all_pct": round(100.0 * s2_cnt / max(1, n), 2),
            "s2_calls_eligible": s2_elig_cnt,
            "s2_rate_eligible_pct": round(100.0 * s2_elig_cnt / max(1, len(elig_idxs)), 2) if elig_idxs else 0.0,
            "s2_total_tokens": tot_s2_toks,
            "mean_branch_latency_s": round(tot_lat / max(1, n), 3),
            "_vs_vec": vs_list,
            "_kf1_vec": kf1_list,
        }

    p_force_s1 = _agg_policy(lambda r: False)
    p_force_s2 = _agg_policy(lambda r: True)
    p_legacy = _agg_policy(lambda r: bool(r.get("legacy_rule_to_s2", True)))
    p_gate = _agg_policy(lambda r: float(r["p_span"]) >= threshold)
    p_oracle = _agg_policy(
        lambda r: (
            float(r["s2_metrics"]["value_score"]) > float(r["s1_metrics"]["value_score"])
            or (
                float(r["s2_metrics"]["value_score"]) == float(r["s1_metrics"]["value_score"])
                and float(r["s2_metrics"]["is_schema_compliant"]) > float(r["s1_metrics"]["is_schema_compliant"])
            )
        )
    )

    # Exact expectation of Call-Matched Random Routing on eligible subset
    k_s2 = p_gate["s2_calls_eligible"]
    rate_elig = (k_s2 / len(elig_idxs)) if elig_idxs else 0.0
    rand_vs_expected = (1.0 - rate_elig) * p_force_s1["value_score_pct"] + rate_elig * p_force_s2["value_score_pct"]
    rand_kf1_expected = (1.0 - rate_elig) * p_force_s1["key_f1_pct"] + rate_elig * p_force_s2["key_f1_pct"]

    # Token-budget-matched random Monte Carlo (500 draws)
    target_s2_elig_toks = sum(
        int(records[i].get("s2_prompt_tokens", 0)) + int(records[i].get("s2_completion_tokens", 0))
        for i in elig_idxs
        if float(records[i]["p_span"]) >= threshold
    )
    rng_tok = random.Random(1211)
    tok_rand_vs: list[float] = []
    if elig_idxs:
        for _ in range(500):
            perm = list(elig_idxs)
            rng_tok.shuffle(perm)
            used_t = 0
            chosen_s2: set[int] = set()
            for idx_e in perm:
                it_t = int(records[idx_e].get("s2_prompt_tokens", 0)) + int(records[idx_e].get("s2_completion_tokens", 0))
                if used_t + it_t <= target_s2_elig_toks:
                    chosen_s2.add(idx_e)
                    used_t += it_t
            tot_v = 0.0
            for idx_all, r in enumerate(records):
                if r["route"] != "eligible" or idx_all in chosen_s2:
                    tot_v += 100.0 * float(r["s2_metrics"]["value_score"])
                else:
                    tot_v += 100.0 * float(r["s1_metrics"]["value_score"])
            tok_rand_vs.append(tot_v / n)

    # Paired bootstrap CIs for Learned Gate (@ threshold) minus each baseline on continuous Value Score
    gate_vs = p_gate["_vs_vec"]
    contrasts_vs = {}
    for bname, bpol in [
        ("force_s1", p_force_s1),
        ("force_s2", p_force_s2),
        ("legacy_regex_rule", p_legacy),
    ]:
        bvec = bpol["_vs_vec"]
        diffs = [g - b for g, b in zip(gate_vs, bvec)]
        wins = sum(1 for d in diffs if d > 1e-6)
        losses = sum(1 for d in diffs if d < -1e-6)
        ties = n - wins - losses
        elig_diffs = [gate_vs[i] - bvec[i] for i in elig_idxs]
        contrasts_vs[bname] = {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "global_delta_pp": round(sum(diffs) / max(1, n), 3),
            "global_bootstrap_95_ci": _bootstrap_ci_diff(diffs, draws=10000, seed=1211),
            "eligible_delta_pp": round(sum(elig_diffs) / max(1, len(elig_diffs)), 3) if elig_diffs else 0.0,
            "eligible_bootstrap_95_ci": _bootstrap_ci_diff(elig_diffs, draws=10000, seed=1211) if len(elig_diffs) >= 2 else [0.0, 0.0],
        }

    # Threshold Pareto curve
    pareto = []
    for tau in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90, 1.01]:
        pt_pol = _agg_policy(lambda r, t=tau: float(r["p_span"]) >= t)
        pareto.append(
            {
                "threshold": tau,
                "value_score_pct": pt_pol["value_score_pct"],
                "key_f1_pct": pt_pol["key_f1_pct"],
                "schema_compliant_pct": pt_pol["schema_compliant_pct"],
                "s2_rate_eligible_pct": pt_pol["s2_rate_eligible_pct"],
                "s2_rate_all_pct": pt_pol["s2_rate_all_pct"],
                "s2_total_tokens": pt_pol["s2_total_tokens"],
                "mean_branch_latency_s": pt_pol["mean_branch_latency_s"],
            }
        )

    # Export `paired_gate.py`-compatible CSV (binary success: schema_compliant AND value_score >= 0.80)
    csv_path = out_dir / "paired_gate_binary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cf:
        w = csv.writer(cf)
        w.writerow(["page_id", "query_id", "route", "p_span", "s1_ok", "s2_ok"])
        for r in records:
            pid = f"page_{r['idx']}"
            qid = f"q_{r['idx']}"
            if r["route"] == "eligible":
                s1_ok = int(r["s1_metrics"]["is_schema_compliant"] >= 1.0 and r["s1_metrics"]["value_score"] >= 0.80)
                s2_ok = int(r["s2_metrics"]["is_schema_compliant"] >= 1.0 and r["s2_metrics"]["value_score"] >= 0.80)
                w.writerow([pid, qid, "eligible", repr(float(r["p_span"])), str(s1_ok), str(s2_ok)])
            else:
                s2_ok = int(r["s2_metrics"]["is_schema_compliant"] >= 1.0 and r["s2_metrics"]["value_score"] >= 0.80)
                w.writerow([pid, qid, "fixed_s2", "", "", str(s2_ok)])

    for pol in (p_force_s1, p_force_s2, p_legacy, p_gate, p_oracle):
        pol.pop("_vs_vec", None)
        pol.pop("_kf1_vec", None)

    return {
        "n_total": n,
        "n_eligible_flat": len(elig_idxs),
        "n_fixed_s2_nested": len(fixed_idxs),
        "eligible_share_pct": round(100.0 * len(elig_idxs) / max(1, n), 2),
        "threshold_frozen": threshold,
        "policies": {
            "force_s1": p_force_s1,
            "force_focused_s2": p_force_s2,
            "legacy_regex_rule": p_legacy,
            "matched_random_calls": {
                "value_score_pct": round(rand_vs_expected, 2),
                "key_f1_pct": round(rand_kf1_expected, 2),
                "s2_calls_eligible": k_s2,
                "s2_rate_eligible_pct": p_gate["s2_rate_eligible_pct"],
            },
            "matched_random_tokens": {
                "value_score_pct": round(sum(tok_rand_vs) / len(tok_rand_vs), 2) if tok_rand_vs else p_force_s1["value_score_pct"],
                "target_s2_eligible_tokens": target_s2_elig_toks,
            },
            "learned_p_span_gate": p_gate,
            "oracle_upper_bound": p_oracle,
        },
        "gate_minus_baseline_value_score": contrasts_vs,
        "pareto_curve": pareto,
        "paired_gate_csv": str(csv_path),
    }


async def run_paired_dual(
    rows: list[dict[str, Any]],
    endpoints: list[str],
    model: str,
    out_dir: Path,
    concurrency: int,
    max_inflight: int,
    threshold: float,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "paired_dual_ckpt.jsonl"
    done_map: dict[int, dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_map[int(rec["idx"])] = rec
        print(f"[SGAI PAIRED] Resuming with {len(done_map)}/{len(rows)} cached items", flush=True)

    client = DualSystemClient(endpoints, s2_model=model, max_inflight_per_endpoint=max_inflight, timeout=180.0)
    sem = asyncio.Semaphore(concurrency)
    wlock = asyncio.Lock()
    rem = [(i, r) for i, r in enumerate(rows) if i not in done_map]
    done_new = errors = 0
    t_all = time.perf_counter()

    async def process_one(idx: int, row: dict[str, Any]) -> None:
        nonlocal done_new, errors
        schema_obj = json.loads(row["schema"])
        gt_obj = json.loads(row["response"])
        html_doc = await asyncio.to_thread(render_markdown_to_html, row["content"])
        url = f"https://scrapegraph100k.bench/item/{idx}"
        page_key = f"sgai_{idx}"

        t0 = time.perf_counter()
        ok = True
        async with sem:
            try:
                _, trace = await extract_rdm_hybrid(
                    client,
                    page_key,
                    html_doc,
                    url,
                    schema_obj,
                    query=SGAI_QUERY,
                    allow_s2_span=True,
                    s1_thinking="off",
                    unlock_flat_span_gate=True,
                    span_gate_threshold=threshold,
                    s2_gate_mode="paired_dual",
                )
                pd = trace["paired_dual"]
                route = pd["route"]
                if route == "eligible":
                    s1_m = score_sgai_item(pd["s1_pred"], schema_obj, gt_obj)
                    s2_m = score_sgai_item(pd["s2_pred"], schema_obj, gt_obj)
                    rec = {
                        "idx": idx,
                        "route": "eligible",
                        "p_span": float(pd["p_span"]),
                        "legacy_rule_to_s2": bool(pd["legacy_rule_to_s2"]),
                        "s1_pred": pd["s1_pred"],
                        "s2_pred": pd["s2_pred"],
                        "s1_metrics": s1_m,
                        "s2_metrics": s2_m,
                        "s1_latency_s": pd["s1_branch"]["latency_s"],
                        "s2_latency_s": pd["s2_branch"]["latency_s"],
                        "s1_calls": pd["s1_branch"]["s1_calls"],
                        "s1_prompt_tokens": pd["s1_branch"]["prompt_tokens"],
                        "s2_prompt_tokens": pd["s2_branch"]["prompt_tokens"],
                        "s2_completion_tokens": pd["s2_branch"]["completion_tokens"],
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                    }
                else:
                    s2_m = score_sgai_item(pd["s2_pred"], schema_obj, gt_obj)
                    rec = {
                        "idx": idx,
                        "route": "fixed_s2",
                        "p_span": None,
                        "legacy_rule_to_s2": True,
                        "s1_pred": None,
                        "s2_pred": pd["s2_pred"],
                        "s1_metrics": None,
                        "s2_metrics": s2_m,
                        "s1_latency_s": 0.0,
                        "s2_latency_s": round(time.perf_counter() - t0, 3),
                        "s2_prompt_tokens": pd.get("s2_prompt_tokens", 0),
                        "s2_completion_tokens": pd.get("s2_completion_tokens", 0),
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                    }
            except Exception as exc:
                ok = False
                errors += 1
                if errors <= 8:
                    print(f"  [SGAI PAIRED ERR] idx={idx}: {type(exc).__name__}: {exc}", flush=True)
                zero_m = score_sgai_item(None, schema_obj, gt_obj)
                rec = {
                    "idx": idx,
                    "route": "fixed_s2",
                    "p_span": None,
                    "legacy_rule_to_s2": True,
                    "s1_pred": None,
                    "s2_pred": None,
                    "s1_metrics": zero_m,
                    "s2_metrics": zero_m,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }

        async with wlock:
            done_map[idx] = rec
            if ok:
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_new += 1
            if done_new % 50 == 0 or done_new == len(rem):
                el = time.perf_counter() - t_all
                pps = done_new / max(1.0, el)
                print(
                    f"  [SGAI PAIRED] {len(done_map)}/{len(rows)} | {pps:.2f} it/s | elapsed={el/60:.1f}m | errs={errors}",
                    flush=True,
                )

    try:
        await asyncio.gather(*(process_one(i, r) for i, r in rem))
    finally:
        usage = client.summary()
        await client.close()

    ordered = [done_map[i] for i in range(len(rows))]
    analysis = analyze_paired_records(ordered, out_dir=out_dir, threshold=threshold)
    analysis["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    analysis["errors"] = errors
    analysis["client_usage_both_arms"] = usage
    (out_dir / "paired_dual_summary.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    p = analysis["policies"]
    print(
        f"[SGAI PAIRED DONE] n={analysis['n_total']} (eligible={analysis['n_eligible_flat']}) | "
        f"Force-S1 VS={p['force_s1']['value_score_pct']:.2f}% | "
        f"Force-S2 VS={p['force_focused_s2']['value_score_pct']:.2f}% | "
        f"LegacyRule VS={p['legacy_regex_rule']['value_score_pct']:.2f}% | "
        f"MatchedRand VS={p['matched_random_calls']['value_score_pct']:.2f}% | "
        f"Gate({threshold:.2f}) VS={p['learned_p_span_gate']['value_score_pct']:.2f}% (S2-elig={p['learned_p_span_gate']['s2_rate_eligible_pct']:.1f}%) | "
        f"Oracle VS={p['oracle_upper_bound']['value_score_pct']:.2f}%",
        flush=True,
    )
    return analysis


async def run_direct_sgai(
    items: list[dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    out_dir: Path,
    concurrency: int,
    use_json_schema: bool,
    reasoning_effort: str = "",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "direct_ckpt.jsonl"
    done_map: dict[int, dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_map[int(rec["idx"])] = rec
        print(f"[SGAI DIRECT {model}] Resuming with {len(done_map)}/{len(items)} cached items", flush=True)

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
    sem = asyncio.Semaphore(concurrency)
    wlock = asyncio.Lock()
    rem = [it for it in items if int(it["idx"]) not in done_map]
    done_new = errors = 0
    t_all = time.perf_counter()

    async def handle_one(k_i: int, it: dict[str, Any]) -> None:
        nonlocal done_new, errors
        idx = int(it["idx"])
        schema_obj = it["schema_obj"]
        gt_obj = it["gt_obj"]
        if "system_prompt" in it:
            sys_p, usr_p = it["system_prompt"], it["user_prompt"]
        else:
            html_doc = await asyncio.to_thread(render_markdown_to_html, it["content"])
            sys_p, usr_p = await asyncio.to_thread(
                build_equal_evidence_sgai_prompt, html_doc, f"https://scrapegraph100k.bench/item/{idx}", schema_obj
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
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
                "json_schema": {"name": "extraction", "schema": schema_obj, "strict": True},
            }
        else:
            payload["response_format"] = {"type": "json_object"}

        hc = http_clients[k_i % len(http_clients)]
        t0 = time.perf_counter()
        ok = False
        pt = ct = rt = 0
        pred_obj: Any = None
        async with sem:
            for attempt in range(12):
                try:
                    path = "/chat/completions" if eps[0].endswith("/v1") else "/v1/chat/completions"
                    resp = await hc.post(path, json=payload)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 11:
                        ra = float(resp.headers.get("retry-after") or 0.0)
                        await asyncio.sleep(max(ra, min(25.0, 2.0 * (1.55**attempt))) + random.uniform(0.2, 1.5))
                        continue
                    if resp.status_code == 400 and "response_format" in payload:
                        payload["response_format"] = {"type": "json_object"}
                        resp = await hc.post(path, json=payload)
                        if resp.status_code == 400:
                            payload.pop("response_format", None)
                            resp = await hc.post(path, json=payload)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                    data = resp.json()
                    u = data.get("usage") or {}
                    pt = int(u.get("prompt_tokens") or 0)
                    ct = int(u.get("completion_tokens") or 0)
                    rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    content = data["choices"][0]["message"].get("content") or ""
                    parsed = _parse_json_lenient(content)
                    pred_obj = _coerce_parsed_by_schema(parsed, _deref_json_schema(schema_obj)) if parsed is not None else None
                    ok = True
                    break
                except Exception as exc:
                    if attempt == 11:
                        errors += 1
                        if errors <= 8:
                            print(f"  [SGAI DIRECT ERR] idx={idx}: {exc}", flush=True)
                    else:
                        await asyncio.sleep(min(20.0, 1.5 * (1.5**attempt)) + random.uniform(0.2, 1.2))

        dt = time.perf_counter() - t0
        m = score_sgai_item(pred_obj, schema_obj, gt_obj)
        rec = {
            "idx": idx,
            "pred": pred_obj,
            "metrics": m,
            "elapsed_s": round(dt, 3),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
        }
        async with wlock:
            done_map[idx] = rec
            if ok:
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_new += 1
            if done_new % 50 == 0 or done_new == len(rem):
                el = time.perf_counter() - t_all
                pps = done_new / max(1.0, el)
                print(
                    f"  [SGAI DIRECT {model}] {len(done_map)}/{len(items)} | {pps:.2f} it/s | elapsed={el/60:.1f}m | errs={errors}",
                    flush=True,
                )

    try:
        await asyncio.gather(*(handle_one(i, it) for i, it in enumerate(rem)))
    finally:
        await asyncio.gather(*(hc.aclose() for hc in http_clients))

    ordered = [done_map[int(it["idx"])] for it in items]
    n = max(1, len(ordered))
    summary = {
        "model": model,
        "mode": "s2_equal_evidence",
        "n": len(ordered),
        "wall_seconds": round(time.perf_counter() - t_all, 2),
        "mean_latency_s": round(sum(r["elapsed_s"] for r in ordered) / n, 3),
        "errors": errors,
        "is_valid_json_pct": round(100.0 * sum(r["metrics"]["is_valid_json"] for r in ordered) / n, 2),
        "schema_compliant_pct": round(100.0 * sum(r["metrics"]["is_schema_compliant"] for r in ordered) / n, 2),
        "key_f1_pct": round(100.0 * sum(r["metrics"]["key_f1"] for r in ordered) / n, 2),
        "value_score_pct": round(100.0 * sum(r["metrics"]["value_score"] for r in ordered) / n, 2),
        "overall_bleu_pct": round(100.0 * sum(r["metrics"]["overall_bleu"] for r in ordered) / n, 2),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in ordered),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in ordered),
        "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in ordered),
    }
    (out_dir / "direct_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[SGAI DIRECT DONE {model}] n={summary['n']} | Compliant={summary['schema_compliant_pct']:.2f}% | "
        f"Key-F1={summary['key_f1_pct']:.2f}% | ValueScore={summary['value_score_pct']:.2f}% | "
        f"mean_lat={summary['mean_latency_s']}s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=None)
    ap.add_argument("--prompts-jsonl", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["paired_dual", "s2_equal_evidence", "dump_prompts"], default="paired_dual")
    ap.add_argument("--endpoints", default="http://127.0.0.1:18530")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-inflight", type=int, default=28)
    ap.add_argument("--threshold", type=float, default=0.15)
    ap.add_argument("--use-json-schema", action="store_true")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "s2_equal_evidence" and args.prompts_jsonl and args.prompts_jsonl.exists():
        items = []
        for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                items.append(r)
        if args.limit > 0:
            items = items[: args.limit]
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        asyncio.run(
            run_direct_sgai(
                items=items,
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

    assert args.parquet is not None and args.parquet.exists(), f"--parquet not found: {args.parquet}"
    rows = pq.read_table(args.parquet).to_pylist()
    if args.limit > 0:
        rows = rows[: args.limit]

    if args.mode == "dump_prompts":
        assert args.prompts_jsonl is not None
        args.prompts_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.prompts_jsonl.open("w", encoding="utf-8") as pf:
            for idx, r in enumerate(rows):
                schema_obj = json.loads(r["schema"])
                gt_obj = json.loads(r["response"])
                html_doc = render_markdown_to_html(r["content"])
                sp, up = build_equal_evidence_sgai_prompt(html_doc, f"https://scrapegraph100k.bench/item/{idx}", schema_obj)
                psha = hashlib.sha256((sp + "\n---\n" + up).encode("utf-8")).hexdigest()
                pf.write(
                    json.dumps(
                        {
                            "idx": idx,
                            "schema_obj": schema_obj,
                            "gt_obj": gt_obj,
                            "system_prompt": sp,
                            "user_prompt": up,
                            "prompt_sha256": psha,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"[SGAI DUMP-PROMPTS] Wrote {len(rows)} prompts -> {args.prompts_jsonl}", flush=True)
        return

    if args.mode == "s2_equal_evidence":
        items = [
            {
                "idx": idx,
                "content": r["content"],
                "schema_obj": json.loads(r["schema"]),
                "gt_obj": json.loads(r["response"]),
            }
            for idx, r in enumerate(rows)
        ]
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        asyncio.run(
            run_direct_sgai(
                items=items,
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
    asyncio.run(
        run_paired_dual(
            rows=rows,
            endpoints=eps,
            model=args.model,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            max_inflight=args.max_inflight,
            threshold=args.threshold,
        )
    )


if __name__ == "__main__":
    main()
