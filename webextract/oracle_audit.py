"""Oracle Upper-Bound Recall Audit for Multi-Channel Parser on Zyte-140 and SWDE-800.

Measures the theoretical ceiling of our candidate representation BEFORE calling any model:
  "If a perfect decision model selects from our extracted multi-channel candidates
   (DOM text nodes + HTML attributes + JSON-LD/meta/microdata/script/URL KV),
   what is the maximum achievable score?"
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from webextract.benchmarks import (
    SWDE_UNAVAILABLE_GROUPS,
    load_swde,
    load_zyte,
    score_swde,
    score_zyte,
    swde_canonical_text,
)
from webextract.parser import ParsedPage, norm_ws, parse_html, parse_price_number


def _all_price_candidates(page: ParsedPage) -> list[tuple[str, str]]:
    """Return list of (normalized_decimal_str, source_channel) price candidates."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(raw: str, ch: str) -> None:
        p = parse_price_number(raw)
        if p and p not in seen:
            seen.add(p)
            out.append((p, ch))
        # Also try raw decimal directly if simple
        s = norm_ws(raw).replace(",", "")
        if re.fullmatch(r"\d+(?:\.\d+)?", s) and s not in seen:
            seen.add(s)
            out.append((s, ch))

    for tn in page.text_nodes:
        if re.search(r"\d", tn.text):
            add(tn.text, "dom_text")
            if tn.element_text:
                add(tn.element_text, "dom_elem")
    for an in page.attr_nodes:
        if re.search(r"\d", an.value) and any(k in an.attr for k in ("price", "content", "value")):
            add(an.value, f"attr:{an.attr}")
    for mn in page.meta_nodes:
        if re.search(r"\d", mn.value) and any(k in mn.key.lower() for k in ("price", "amount", "offer")):
            add(mn.value, f"meta:{mn.source}")
    return out


def _all_sku_candidates(page: ParsedPage) -> list[tuple[str, str]]:
    """Return list of (sku_candidate_str, source_channel)."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(val: str, ch: str) -> None:
        v = norm_ws(val)
        if not v or len(v) > 80:
            return
        if v not in seen:
            seen.add(v)
            out.append((v, ch))

    # Channel 3: Structured metadata / script / URL / form
    for mn in page.meta_nodes:
        add(mn.value, f"meta:{mn.source}")
    # Channel 2: Attributes
    for an in page.attr_nodes:
        add(an.value, f"attr:{an.attr}")
    # Channel 1: DOM text nodes (full text + alphanumeric code tokens inside short nodes)
    CODE_TOK_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{2,35}")
    for tn in page.text_nodes:
        if len(tn.text) <= 80:
            add(tn.text, "dom_text")
        if len(tn.text) <= 160:
            for m in CODE_TOK_RE.finditer(tn.text):
                tok = m.group(0).strip(".,;:()[]{}")
                if len(tok) >= 3 and re.search(r"\d", tok):
                    add(tok, "dom_token")
    return out


def audit_zyte(zyte_dir: Path) -> dict:
    cases = load_zyte(zyte_dir)
    t0 = time.time()
    oracle_preds = {}
    channel_hits = Counter()
    misses = []
    block_counts = []
    node_counts = []
    meta_counts = []

    for c in cases:
        page = parse_html(c.html, c.url)
        block_counts.append(len(page.blocks))
        node_counts.append(len(page.text_nodes))
        meta_counts.append(len(page.meta_nodes))

        ref = c.source_qualified_reference
        # Price oracle
        gold_prices = {Decimal(x) for x in ref.get("price", [])}
        pred_price = None
        if gold_prices:
            for cand, ch in _all_price_candidates(page):
                try:
                    if Decimal(cand) in gold_prices:
                        pred_price = cand
                        channel_hits[f"price:{ch}"] += 1
                        break
                except InvalidOperation:
                    pass
            if pred_price is None:
                misses.append({"id": c.id, "url": c.url, "field": "price", "gold": ref.get("price")})

        # SKU oracle
        gold_skus = set(ref.get("sku", []))
        pred_sku = None
        if gold_skus:
            for cand, ch in _all_sku_candidates(page):
                if cand in gold_skus:
                    pred_sku = cand
                    channel_hits[f"sku:{ch}"] += 1
                    break
            if pred_sku is None:
                # Check if gold SKU even appears anywhere in raw HTML!
                in_raw = any(g in c.html for g in gold_skus)
                misses.append({"id": c.id, "url": c.url, "field": "sku", "gold": sorted(gold_skus), "in_raw_html": in_raw})

        # Availability is a closed 3-way enum choice (always 100% representable in choice space)
        gold_avail = ref.get("availability", [None])[0]
        oracle_preds[c.id] = {
            "price": pred_price,
            "sku": pred_sku,
            "availability": gold_avail,
        }

    elapsed = time.time() - t0
    res_sq = score_zyte(cases, oracle_preds, view="source_qualified")
    res_orig = score_zyte(cases, oracle_preds, view="original")
    print(f"\n================ ZYTE-140 ORACLE AUDIT ({elapsed:.2f}s, {elapsed/len(cases)*1000:.1f}ms/page) ================")
    print(f"Avg blocks={sum(block_counts)/len(cases):.1f}, text_nodes={sum(node_counts)/len(cases):.1f}, meta_nodes={sum(meta_counts)/len(cases):.1f}")
    print(f"[Source-Qualified] Full-page exact: {res_sq['page_exact']:.2f}% ({res_sq['page_exact_count']}/140) | Price F1={res_sq['price_f1']:.4f} | SKU F1={res_sq['sku_f1']:.4f} | Stock F1={res_sq['stock_f1']:.4f}")
    print(f"[Original View]    Full-page exact: {res_orig['page_exact']:.2f}% ({res_orig['page_exact_count']}/140) | Price F1={res_orig['price_f1']:.4f} | SKU F1={res_orig['sku_f1']:.4f}")
    print("Hit channels:", dict(channel_hits.most_common()))
    print(f"Total Oracle misses ({len(misses)}):")
    for m in misses[:20]:
        print(" ", m)
    return {"zyte_sq": res_sq, "misses": misses}


def audit_swde(inputs_jsonl: Path, gt_root: Path) -> dict:
    cases = load_swde(inputs_jsonl, gt_root)
    t0 = time.time()
    oracle_preds = {}
    miss_details = []
    block_counts = []
    node_counts = []
    group_counts = []
    hit_channels = Counter()

    for c in cases:
        page = parse_html(c.html, c.url)
        block_counts.append(len(page.blocks))
        node_counts.append(len(page.text_nodes))
        group_counts.append(len(page.groups))

        # Build normalized candidate pool
        cand_map: dict[str, str] = {}
        for tn in page.text_nodes:
            k = swde_canonical_text(tn.text)
            if k not in cand_map:
                cand_map[k] = "split_sub" if tn.is_split_sub else ("elem" if tn.struct_path.endswith("#elem") else "dom_text")
        for an in page.attr_nodes:
            k = swde_canonical_text(an.value)
            if k not in cand_map:
                cand_map[k] = f"attr:{an.attr}"
        for mn in page.meta_nodes:
            k = swde_canonical_text(mn.value)
            if k not in cand_map:
                cand_map[k] = f"meta:{mn.source}"

        pred = {}
        for fld in c.fields:
            if (c.domain, c.site, fld) in SWDE_UNAVAILABLE_GROUPS:
                pred[fld] = []
                continue
            found = []
            for gv in c.values[fld]:
                gk = swde_canonical_text(gv)
                if gk in cand_map:
                    found.append(gv)
                    hit_channels[cand_map[gk]] += 1
                else:
                    miss_details.append({"id": c.id, "field": fld, "gold": gv, "in_visible": gk in swde_canonical_text(page.full_visible_text)})
            pred[fld] = found
        oracle_preds[c.id] = pred

    elapsed = time.time() - t0
    res = score_swde(cases, oracle_preds, text_matching="whitespace", exclude_unavailable=True)
    print(f"\n================ SWDE-800 ORACLE AUDIT ({elapsed:.2f}s, {elapsed/len(cases)*1000:.1f}ms/page) ================")
    print(f"Avg blocks={sum(block_counts)/len(cases):.1f}, text_nodes={sum(node_counts)/len(cases):.1f}, groups={sum(group_counts)/len(cases):.1f}")
    print(f"Page-hit macro F1: {res['page_hit_macro_f1']*100:.2f}% | Value micro F1: {res['value_micro_f1']*100:.2f}% | Field-set exact: {res['field_set_exact']:.2f}% | Full-page exact: {res['page_exact']:.2f}% ({res['page_exact_count']})")
    print("Domains:", {k: f"{v['page_hit_f1']*100:.2f}%" for k, v in res["domains"].items()})
    print("Hit channels:", dict(hit_channels.most_common()))
    print(f"Missed individual gold values: {len(miss_details)} (in_visible={sum(1 for m in miss_details if m['in_visible'])})")
    for m in miss_details[:15]:
        print(" ", m)
    return {"swde": res, "misses_count": len(miss_details)}


if __name__ == "__main__":
    stage = Path(sys.argv[1])
    audit_zyte(stage / "zyte/extracted")
    audit_swde(stage / "swde/inputs.jsonl", stage / "swde/groundtruth_extracted")
