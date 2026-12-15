"""Score paired binary outcomes on the switchable subset, keeping fixed rows in global metrics.

CSV: page_id,query_id,route,p_span,s1_ok,s2_ok
route = eligible, fixed_s1 or fixed_s2. Use unrounded p_span for eligible rows.
Each fixed row only needs the observed arm. Never mix datasets, thresholds or test cuts.
This script does not call a model, compute F1, or estimate runtime.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random


def evaluate(path, expected, threshold, n_draws, seed):
    if not (0 <= threshold <= 1) or expected < 1 or n_draws < 1:
        raise ValueError("Invalid threshold, expected row count or number of draws")
    clusters = defaultdict(lambda: [0, 0, 0, 0, 0])
    seen = set()
    eligible = to_s2 = fixed_s2 = fixed_hits = best = 0
    gains = [0, 0]
    losses = [0, 0]
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            page, query = row["page_id"].strip(), row["query_id"].strip()
            key = (page, query)
            if key in seen or not all(key):
                raise ValueError(f"Duplicate or empty key {key}")
            seen.add(key)
            route = row["route"]
            if route not in ("eligible", "fixed_s1", "fixed_s2"):
                raise ValueError(f"Invalid route {key}")
            for arm in ("s1", "s2"):
                if route in ("eligible", "fixed_" + arm) and row[arm + "_ok"] not in ("0", "1"):
                    raise ValueError(f"Missing or nonbinary {arm} score at {key}")
            if route == "eligible":
                p = float(row["p_span"])
                if not 0 <= p <= 1:
                    raise ValueError(f"Invalid p_span at {key}")
                left, right = int(row["s1_ok"]), int(row["s2_ok"])
                eligible += 1
                to_s2 += int(p >= threshold)
                gated = right if p >= threshold else left
            else:
                fixed_s2 += int(route == "fixed_s2")
                left = right = gated = int(row[route[6:] + "_ok"])
                fixed_hits += gated
            for i, score in enumerate((left, right)):
                gains[i] += int(gated > score)
                losses[i] += int(gated < score)
            best += max(left, right)
            c = clusters[page]
            for i, v in enumerate((1, left, right, gated, int(route == "eligible"))):
                c[i] += v
    total = len(seen)
    if total != expected:
        raise ValueError(f"Expected {expected} rows but saw {total}")
    groups = list(clusters.values())
    _, s1, s2, g, _ = map(sum, zip(*groups))
    rate = to_s2 / eligible if eligible else 0
    # The expected score of choosing exactly 'to_s2' eligible rows uniformly, without replacement.
    random_hits = s1 * (1 - rate) + s2 * rate
    rng = random.Random(seed)
    diffs = [[], []]
    informative = sum(group[4] > 0 for group in groups)
    if informative >= 2:
        for _ in range(n_draws):
            n, l, r, h, _ = map(sum, zip(*rng.choices(groups, k=len(groups))))
            diffs[0].append(100 * (h - l) / n)
            diffs[1].append(100 * (h - r) / n)
    def interval(x):
        if not x:
            return None
        x.sort()
        return [round(x[round((len(x) - 1) * q)], 4) for q in (.025, .975)]
    contrasts = {}
    for i, (name, baseline) in enumerate((("force_s1", s1), ("force_s2", s2))):
        contrasts[name] = {
            "gains": gains[i], "losses": losses[i],
            "global_delta_pp": round(100 * (g - baseline) / total, 4),
            "global_page_bootstrap_95": interval(diffs[i]),
            "eligible_delta_pp": round(100 * (g - baseline) / eligible, 4) if eligible else None,
        }
    return {
        "n": total, "pages": len(groups), "eligible": eligible, "eligible_pages": informative,
        "threshold": threshold, "seed": seed, "draws": n_draws if informative >= 2 else 0,
        "s2_eligible": to_s2, "s2_all": fixed_s2 + to_s2,
        "global_correct": {"force_s1": s1, "force_s2": s2, "gate": g, "oracle": best,
                           "matched_random_expected": round(random_hits, 5)},
        "fixed_hits": fixed_hits, "gate_minus_baseline": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1211)
    a = parser.parse_args()
    print(json.dumps(evaluate(a.csv, a.expected, a.threshold, a.draws, a.seed), indent=2))
