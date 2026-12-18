#!/usr/bin/env python3
r"""Offline reproduction script for Table 2 (ScrapeGraphAI-100k).

Computes continuous Strict Value (is_schema_compliant * value_score), Raw Value,
and post-coercion Schema% on:
  - clean_2708 (disjoint test \ human_eval: n = 2,708)
  - flat_1458  (switchable flat / scalar-array queries: n = 1,458)
  - nested_1250 (fixed System-2 nested object schemas: n = 1,250)
  - full_2808  (upstream test split before deduplication: n = 2,808)

Also computes 10,000-draw paired Bootstrap 95% confidence intervals for:
  - Learned p_span Gate (tau=0.15) vs. Matched-Budget Random Route
  - Learned p_span Gate (tau=0.15) vs. Focused System 2
  - Learned p_span Gate (tau=0.15) vs. Force System 1 on Flat
  - Focused System 2 vs. SFT Direct / Base Direct / GPT-6-Luna / DeepSeek

Usage:
  python audit_tools/compute_sgai_2708.py \
      --sgai-dir ./data/scrapegraph100k \
      --results-dir ./results/sgai_test_2808 \
      --tau 0.15 \
      --out ./results/sgai_test_2808/table2_repro_summary.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def norm_schema(s: str) -> str:
    try:
        return json.dumps(json.loads(s), sort_keys=True, ensure_ascii=False)
    except Exception:
        return s.strip()


def bootstrap_ci_diff(diffs: list[float], draws: int = 10000, seed: int = 1211) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(diffs)
    mean = sum(diffs) / max(1, n)
    means = [sum(rng.choices(diffs, k=n)) / max(1, n) for _ in range(draws)]
    means.sort()
    return {
        "delta_pp": round(mean, 2),
        "ci95": [
            round(means[round((draws - 1) * 0.025)], 2),
            round(means[round((draws - 1) * 0.975)], 2),
        ],
    }


def load_overlap_indices(sgai_dir: Path | None, overlap_json: Path | None) -> list[int]:
    if overlap_json and overlap_json.exists():
        data = json.loads(overlap_json.read_text(encoding="utf-8"))
        return sorted(int(i) for i in data["overlap_test_indices"])
    if sgai_dir is None:
        raise ValueError("Provide either --sgai-dir (containing human_eval.parquet & test.parquet) or --overlap-json")
    import pyarrow.parquet as pq

    he_rows = pq.read_table(sgai_dir / "human_eval.parquet").to_pylist()
    te_rows = pq.read_table(sgai_dir / "test.parquet").to_pylist()
    he_by_cs = {(r["content"], norm_schema(r["schema"])): i for i, r in enumerate(he_rows)}
    overlap = [ti for ti, tr in enumerate(te_rows) if (tr["content"], norm_schema(tr["schema"])) in he_by_cs]
    return sorted(overlap)


def load_jsonl_by_idx(path: Path) -> dict[int, dict[str, Any]]:
    mp: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return mp
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            mp[int(rec["idx"])] = rec
    return mp


def metrics_pct(m: dict[str, Any]) -> tuple[float, float, float]:
    c = float(m["is_schema_compliant"])
    v = float(m["value_score"])
    return c * 100.0, c * v * 100.0, v * 100.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce ScrapeGraphAI-100k Table 2 metrics & paired Bootstrap 95% CIs.")
    ap.add_argument("--sgai-dir", type=Path, default=None, help="Directory with human_eval.parquet and test.parquet")
    ap.add_argument(
        "--overlap-json",
        type=Path,
        default=Path(__file__).resolve().parent / "sgai_2708_overlap_indices.json",
        help="Optional precomputed 100 overlap indices JSON (used if --sgai-dir is omitted)",
    )
    ap.add_argument("--results-dir", type=Path, required=True, help="Directory with per-model JSONL evaluation outputs")
    ap.add_argument("--tau", type=float, default=0.15, help="Frozen p_span gate threshold (default: 0.15)")
    ap.add_argument("--draws", type=int, default=10000, help="Paired bootstrap resamples (default: 10000)")
    ap.add_argument("--seed", type=int, default=1211, help="Bootstrap RNG seed (default: 1211)")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = ap.parse_args()

    overlap_list = load_overlap_indices(args.sgai_dir, args.overlap_json if args.sgai_dir is None else None)
    overlap_set = set(overlap_list)

    zero_rec = {"metrics": {"is_valid_json": 0.0, "is_schema_compliant": 0.0, "key_f1": 0.0, "value_score": 0.0}}
    paired_map = load_jsonl_by_idx(args.results_dir / "webextract_jev_paired" / "paired_dual_ckpt.jsonl")
    if not paired_map:
        paired_map = load_jsonl_by_idx(args.results_dir / "paired_dual_ckpt.jsonl")
    if not paired_map:
        raise FileNotFoundError(f"Could not find paired_dual_ckpt.jsonl under {args.results_dir}")

    total_n = len(paired_map)
    clean_idxs = [i for i in range(total_n) if i not in overlap_set]
    flat_idxs = [i for i in clean_idxs if paired_map[i]["route"] == "eligible"]
    nest_idxs = [i for i in clean_idxs if paired_map[i]["route"] != "eligible"]

    direct_sources = {
        "deepseek_direct": load_jsonl_by_idx(args.results_dir / "deepseek_v41_flash_equal_evidence" / "direct_ckpt.jsonl"),
        "gpt6_luna_direct": load_jsonl_by_idx(args.results_dir / "gpt6_luna_low_equal_evidence" / "direct_ckpt.jsonl"),
        "base_qwen4_direct": load_jsonl_by_idx(args.results_dir / "base_qwen4_equal_evidence" / "direct_ckpt.jsonl"),
        "sft_qwen4_direct": load_jsonl_by_idx(args.results_dir / "webextract_rdm_sft_fullpage_equal_evidence" / "direct_ckpt.jsonl"),
    }

    gate_flat_s2 = sum(1 for i in flat_idxs if float(paired_map[i]["p_span"]) >= args.tau)
    gate_flat_rate = gate_flat_s2 / max(1, len(flat_idxs))

    def collect_vecs(method: str, idxs: list[int]) -> tuple[list[float], list[float], list[float]]:
        sch, st, rw = [], [], []
        for i in idxs:
            if method in direct_sources:
                c, s, v = metrics_pct(direct_sources[method].get(i, zero_rec)["metrics"])
            elif method == "force_s1":
                r = paired_map[i]
                m = r["s2_metrics"] if r["route"] != "eligible" else r["s1_metrics"]
                c, s, v = metrics_pct(m)
            elif method == "focused_s2":
                c, s, v = metrics_pct(paired_map[i]["s2_metrics"])
            elif method == "learned_gate":
                r = paired_map[i]
                use_s2 = (r["route"] != "eligible") or (float(r["p_span"]) >= args.tau)
                c, s, v = metrics_pct(r["s2_metrics"] if use_s2 else r["s1_metrics"])
            elif method == "random_expected":
                r = paired_map[i]
                if r["route"] != "eligible":
                    c, s, v = metrics_pct(r["s2_metrics"])
                else:
                    c1, s1, v1 = metrics_pct(r["s1_metrics"])
                    c2, s2, v2 = metrics_pct(r["s2_metrics"])
                    p = gate_flat_rate
                    c = (1.0 - p) * c1 + p * c2
                    s = (1.0 - p) * s1 + p * s2
                    v = (1.0 - p) * v1 + p * v2
            else:
                raise KeyError(method)
            sch.append(c)
            st.append(s)
            rw.append(v)
        return sch, st, rw

    active_methods = [k for k, v in direct_sources.items() if v] + [
        "force_s1",
        "random_expected",
        "learned_gate",
        "focused_s2",
    ]

    splits_out: dict[str, Any] = {}
    for split_name, idxs in [
        ("clean_2708", clean_idxs),
        ("flat_1458", flat_idxs),
        ("nested_1250", nest_idxs),
        ("full_2808", list(range(total_n))),
    ]:
        rows: dict[str, Any] = {}
        vecs: dict[str, tuple[list[float], list[float], list[float]]] = {}
        for m in active_methods:
            c, s, v = collect_vecs(m, idxs)
            vecs[m] = (c, s, v)
            rows[m] = {
                "n": len(idxs),
                "schema_pct": round(sum(c) / len(idxs), 2),
                "strict_pct": round(sum(s) / len(idxs), 2),
                "raw_pct": round(sum(v) / len(idxs), 2),
            }
        cis = {
            "gate_minus_random_strict": bootstrap_ci_diff(
                [a - b for a, b in zip(vecs["learned_gate"][1], vecs["random_expected"][1])],
                draws=args.draws,
                seed=args.seed,
            ),
            "gate_minus_focused_s2_strict": bootstrap_ci_diff(
                [a - b for a, b in zip(vecs["learned_gate"][1], vecs["focused_s2"][1])],
                draws=args.draws,
                seed=args.seed,
            ),
            "gate_minus_force_s1_strict": bootstrap_ci_diff(
                [a - b for a, b in zip(vecs["learned_gate"][1], vecs["force_s1"][1])],
                draws=args.draws,
                seed=args.seed,
            ),
            "focused_s2_minus_force_s1_strict": bootstrap_ci_diff(
                [a - b for a, b in zip(vecs["focused_s2"][1], vecs["force_s1"][1])],
                draws=args.draws,
                seed=args.seed,
            ),
        }
        if "sft_qwen4_direct" in vecs:
            cis["focused_s2_minus_sft_direct_strict"] = bootstrap_ci_diff(
                [a - b for a, b in zip(vecs["focused_s2"][1], vecs["sft_qwen4_direct"][1])],
                draws=args.draws,
                seed=args.seed,
            )
        if "base_qwen4_direct" in vecs:
            cis["focused_s2_minus_base_direct_strict"] = bootstrap_ci_diff(
                [a - b for a, b in zip(vecs["focused_s2"][1], vecs["base_qwen4_direct"][1])],
                draws=args.draws,
                seed=args.seed,
            )
        splits_out[split_name] = {"rows": rows, "bootstrap_95ci": cis}

    report = {
        "tau": args.tau,
        "overlap_count": len(overlap_set),
        "clean_n": len(clean_idxs),
        "flat_n": len(flat_idxs),
        "nested_n": len(nest_idxs),
        "gate_flat_s2_calls": gate_flat_s2,
        "gate_flat_s2_rate_pct": round(gate_flat_rate * 100.0, 2),
        "splits": splits_out,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
