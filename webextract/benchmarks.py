"""Exact Webstone-faithful offline loaders and scorers for all 3 target benchmarks:
  1. LexBench-Zyte-Product-Extraction (140 pages, original & source-qualified views)
  2. LexBench-SWDE (800 pages, 320 site-field groups, MarkupLM page-hit macro F1 + value micro F1 + full-page exact)
  3. LexBench-Web-Extract (live / frozen / snapshot-mirror query catalogs, Draft 2020-12 strict schema + typed canonical equality)
"""

from __future__ import annotations

import gzip
import hashlib
import html as html_lib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# 1. Zyte Product Extraction (140 pages)
# ---------------------------------------------------------------------------

PRODUCT_FIELDS = ("price", "sku", "availability")
PRODUCT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "price": {
            "type": ["number", "null"],
            "description": (
                "Current price of the page's main product, not original price "
                "or a recommendation. Null if absent."
            ),
        },
        "sku": {
            "type": ["string", "null"],
            "description": "Main product SKU or unique product identifier. Null if absent.",
        },
        "availability": {
            "type": ["string", "null"],
            "enum": ["InStock", "OutOfStock", None],
            "description": "Main product stock status. Null if unknown.",
        },
    },
    "required": ["price", "sku", "availability"],
    "additionalProperties": False,
}


@dataclass
class ZyteCase:
    id: str
    url: str
    html: str
    html_sha256: str
    reference: dict[str, list[str]]
    source_qualified_reference: dict[str, list[str]]


def load_zyte(zyte_extracted_dir: Path) -> list[ZyteCase]:
    """Load all 140 Zyte product pages + both reference views."""
    defs = zyte_extracted_dir / "definitions"
    tasks = json.loads((defs / "tasks.json").read_text(encoding="utf-8"))["cases"]
    cases: list[ZyteCase] = []
    for item in tasks:
        raw_gz = (defs / item["html_path"]).read_bytes()
        raw_html = gzip.decompress(raw_gz)
        # Try utf-8 then latin-1 fallback
        try:
            text = raw_html.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_html.decode("latin-1")
        cases.append(
            ZyteCase(
                id=item["id"],
                url=item["url"],
                html=text,
                html_sha256=item["html_sha256"],
                reference=item["reference"],
                source_qualified_reference=item.get("source_qualified_reference", item["reference"]),
            )
        )
    return cases


def _hard_match(true_set: set[Any], pred: Any) -> tuple[int, int, int]:
    tp = fp = fn = 0
    if pred is None:
        if true_set:
            fn += 1
    else:
        if pred in true_set:
            tp += 1
        else:
            fp += 1
            if true_set:
                fn += 1
    return tp, fp, fn


def _decimal_match(true_set: set[str], pred: Any) -> tuple[int, int, int]:
    t_dec = {Decimal(str(x)) for x in true_set}
    if pred is None:
        p_dec = None
    else:
        try:
            p_dec = Decimal(str(pred))
            if not p_dec.is_finite():
                p_dec = "__INVALID__"
        except (InvalidOperation, ValueError):
            p_dec = "__INVALID__"
    return _hard_match(t_dec, p_dec)


def _prf(tp_fp_fns: list[tuple[int, int, int]]) -> dict[str, float]:
    tp = sum(x[0] for x in tp_fp_fns)
    fp = sum(x[1] for x in tp_fp_fns)
    fn = sum(x[2] for x in tp_fp_fns)
    p = 1.0 if (fp == 0 and fn == 0) else (0.0 if (tp == 0 and fp == 0) else tp / (tp + fp))
    r = 1.0 if (fp == 0 and fn == 0) else (0.0 if (tp == 0 and fn == 0) else tp / (tp + fn))
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"f1": f1, "precision": p, "recall": r, "tp": tp, "fp": fp, "fn": fn}


def normalize_zyte_pred(pred: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize prediction dict to official Zyte evaluator fields."""
    if not isinstance(pred, dict):
        return {"price": None, "sku": None, "availability": None, "InStock": None, "OutOfStock": None}
    price = pred.get("price")
    if isinstance(price, bool):
        price = None
    elif price is not None:
        s = str(price).strip()
        price = s if s else None
    sku = pred.get("sku")
    if isinstance(sku, (bool, list, dict)):
        sku = None
    elif sku is not None:
        s = str(sku).strip()
        sku = s if s else None
    avail = pred.get("availability")
    if avail not in ("InStock", "OutOfStock"):
        avail = None
    return {
        "price": price,
        "sku": sku,
        "availability": avail,
        "InStock": "InStock" if avail == "InStock" else None,
        "OutOfStock": "OutOfStock" if avail == "OutOfStock" else None,
    }


def score_zyte(
    cases: list[ZyteCase],
    predictions: dict[str, dict[str, Any]],
    *,
    view: str = "source_qualified",
) -> dict[str, Any]:
    """Score Zyte Product Extraction matching Webstone v1.0.1 exactly."""
    attrs = {
        "price": _decimal_match,
        "sku": _hard_match,
        "availability": _hard_match,
        "InStock": _hard_match,
        "OutOfStock": _hard_match,
    }
    attr_tuples: dict[str, list[tuple[int, int, int]]] = {a: [] for a in attrs}
    page_exact_ok = 0
    null_total = 0
    null_ok = 0
    errors: list[dict[str, Any]] = []

    for c in cases:
        ref = c.source_qualified_reference if view == "source_qualified" else c.reference
        # Derive InStock/OutOfStock in ref if absent
        ref_full = dict(ref)
        avail_vals = set(ref_full.get("availability", []))
        if "InStock" not in ref_full:
            ref_full["InStock"] = ["InStock"] if "InStock" in avail_vals else []
        if "OutOfStock" not in ref_full:
            ref_full["OutOfStock"] = ["OutOfStock"] if "OutOfStock" in avail_vals else []

        pred = normalize_zyte_pred(predictions.get(c.id))
        page_ok = True
        case_err: dict[str, Any] = {"id": c.id, "url": c.url, "fields": {}}
        for attr, matcher in attrs.items():
            true_vals = set(ref_full.get(attr, []))
            t = matcher(true_vals, pred.get(attr))
            attr_tuples[attr].append(t)
            if attr in PRODUCT_FIELDS:
                if not true_vals:
                    null_total += 1
                    if pred.get(attr) is None:
                        null_ok += 1
                if t[1] > 0 or t[2] > 0:
                    page_ok = False
                    case_err["fields"][attr] = {"gold": sorted(true_vals), "pred": pred.get(attr)}
        if page_ok:
            page_exact_ok += 1
        else:
            errors.append(case_err)

    metrics = {a: _prf(v) for a, v in attr_tuples.items()}
    return {
        "benchmark": "lexbench-zyte-product-extraction",
        "view": view,
        "cases": len(cases),
        "page_exact": page_exact_ok / len(cases) * 100.0 if cases else 0.0,
        "page_exact_count": page_exact_ok,
        "price_f1": metrics["price"]["f1"],
        "sku_f1": metrics["sku"]["f1"],
        "stock_f1": metrics["availability"]["f1"],
        "out_of_stock_f1": metrics["OutOfStock"]["f1"],
        "null_accuracy": (null_ok / null_total * 100.0) if null_total else 100.0,
        "null_count": f"{null_ok}/{null_total}",
        "per_attribute": metrics,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 2. SWDE-800 (8 domains x 10 sites x 10 pages = 800 pages)
# ---------------------------------------------------------------------------

SWDE_UNAVAILABLE_GROUPS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("auto", "aol", "engine"),
        ("job", "careerbuilder", "date_posted"),
        ("job", "monster", "date_posted"),
        ("nbaplayer", "nba", "team"),
        ("university", "collegetoolkit", "phone"),
        ("university", "princetonreview", "website"),
    }
)


@dataclass
class SWDECase:
    id: str
    domain: str
    site: str
    page_stem: str
    url: str
    html: str
    html_sha256: str
    fields: list[str]
    schema: dict[str, Any]
    values: dict[str, list[str]]


def swde_canonical_text(value: str) -> str:
    """Whitespace + HTML entity canonicalization matching Webstone swde.py."""
    return " ".join(html_lib.unescape(value).replace("\xa0", " ").split())


def load_swde(inputs_jsonl: Path, groundtruth_root: Path) -> list[SWDECase]:
    """Load all 800 SWDE pages with official ground truth."""
    gt_dir = groundtruth_root / "groundtruth" if (groundtruth_root / "groundtruth").is_dir() else groundtruth_root
    gt_map: dict[tuple[str, str], dict[str, dict[str, list[str]]]] = defaultdict(dict)
    for txt in sorted(gt_dir.rglob("*.txt")):
        domain, site, field = txt.stem.split("-", 2)
        labels: dict[str, list[str]] = {}
        for line in txt.read_text(encoding="utf-8-sig").splitlines()[2:]:
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            cnt = int(parts[1])
            labels[parts[0]] = [] if cnt == 0 else parts[2:]
        gt_map[(domain, site)][field] = labels

    cases: list[SWDECase] = []
    with inputs_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row["id"]
            dom = row["domain"]
            parts = cid.split("-")
            stem = parts[-1]
            site = "-".join(parts[1:-1])
            site_gt = gt_map[(dom, site)]
            fields = sorted(site_gt.keys())
            values = {fld: list(site_gt[fld][stem]) for fld in fields}
            schema = {
                "type": "object",
                "properties": {
                    fld: {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            f"All {fld.replace('_', ' ')} values of the main {dom} "
                            "record, copied exactly from the page. Empty array if absent."
                        ),
                    }
                    for fld in fields
                },
                "required": fields,
                "additionalProperties": False,
            }
            cases.append(
                SWDECase(
                    id=cid,
                    domain=dom,
                    site=site,
                    page_stem=stem,
                    url=row["source_url"],
                    html=row["html"],
                    html_sha256=row["html_sha256"],
                    fields=fields,
                    schema=schema,
                    values=values,
                )
            )
    return cases


def score_swde(
    cases: list[SWDECase],
    predictions: dict[str, dict[str, list[str]]],
    *,
    text_matching: str = "whitespace",
    exclude_unavailable: bool = True,
) -> dict[str, Any]:
    """Score SWDE-800 matching Webstone swde.py exactly."""
    unavail = SWDE_UNAVAILABLE_GROUPS if exclude_unavailable else frozenset()
    groups: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"truth_pages": 0, "predicted_pages": 0, "hit_pages": 0}
    )
    exact = {"correct": 0, "total": 0}
    vc = {"tp": 0, "fp": 0, "fn": 0}
    page_exact_ok = 0
    page_exact_total = 0
    null_ok = 0
    null_total = 0

    def norm(v: str) -> str:
        return swde_canonical_text(v) if text_matching == "whitespace" else v

    for c in cases:
        pred = predictions.get(c.id) or {}
        has_unavail = any((c.domain, c.site, f) in unavail for f in c.fields)
        all_fields_ok = True
        for f in c.fields:
            if (c.domain, c.site, f) in unavail:
                continue
            gold_raw = c.values[f]
            gold = [norm(x) for x in gold_raw]
            raw_vals = pred.get(f, [])
            if isinstance(raw_vals, list):
                vals = [norm(x) if isinstance(x, str) else x for x in raw_vals]
                valid = {x for x in vals if isinstance(x, str)}
            else:
                vals = raw_vals
                valid = set()

            g = groups[(c.domain, c.site, f)]
            g["truth_pages"] += bool(gold)
            g["predicted_pages"] += bool(vals) if isinstance(vals, list) else (f in pred)
            g["hit_pages"] += bool(set(gold) & valid)

            is_exact = isinstance(vals, list) and set(gold) == valid and len(valid) == len(vals)
            exact["total"] += 1
            exact["correct"] += int(is_exact)
            if not is_exact:
                all_fields_ok = False

            if not gold:
                null_total += 1
                if isinstance(vals, list) and len(vals) == 0:
                    null_ok += 1

            vc["tp"] += len(set(gold) & valid)
            vc["fp"] += len(valid - set(gold)) + (
                (1 if f in pred else 0)
                if not isinstance(vals, list)
                else sum(not isinstance(x, str) for x in vals)
            )
            vc["fn"] += len(set(gold) - valid)

        if not has_unavail:
            page_exact_total += 1
            if all_fields_ok:
                page_exact_ok += 1

    rows = []
    for (dom, site, fld), cnt in sorted(groups.items()):
        p = cnt["hit_pages"] / (cnt["predicted_pages"] + 1e-6)
        r = cnt["hit_pages"] / (cnt["truth_pages"] + 1e-6)
        f1 = 2 * p * r / (p + r + 1e-6)
        rows.append({"domain": dom, "site": site, "field": fld, **cnt, "precision": p, "recall": r, "f1": f1})

    macro_p = sum(r["precision"] for r in rows) / len(rows) if rows else 0.0
    macro_r = sum(r["recall"] for r in rows) / len(rows) if rows else 0.0
    macro_f1 = sum(r["f1"] for r in rows) / len(rows) if rows else 0.0

    vp = vc["tp"] / max(1, vc["tp"] + vc["fp"])
    vr = vc["tp"] / max(1, vc["tp"] + vc["fn"])
    vf1 = 2 * vp * vr / (vp + vr) if (vp + vr) else 0.0

    domains = {}
    for dom in sorted({c.domain for c in cases}):
        drows = [r for r in rows if r["domain"] == dom]
        domains[dom] = {
            "page_hit_f1": sum(r["f1"] for r in drows) / len(drows) if drows else 0.0,
            "groups": len(drows),
        }

    return {
        "benchmark": "lexbench-swde",
        "text_matching": text_matching,
        "cases": len(cases),
        "site_field_groups": len(rows),
        "page_hit_macro_f1": macro_f1,
        "page_hit_macro_precision": macro_p,
        "page_hit_macro_recall": macro_r,
        "value_micro_f1": vf1,
        "value_micro_precision": vp,
        "value_micro_recall": vr,
        "field_set_exact": exact["correct"] / max(1, exact["total"]) * 100.0,
        "page_exact": page_exact_ok / max(1, page_exact_total) * 100.0,
        "page_exact_count": f"{page_exact_ok}/{page_exact_total}",
        "null_accuracy": null_ok / max(1, null_total) * 100.0 if null_total else 100.0,
        "null_count": f"{null_ok}/{null_total}",
        "domains": domains,
    }


# ---------------------------------------------------------------------------
# 3. LexBench-Web-Extract (Query Catalogs: live / frozen / snapshot-mirror)
# ---------------------------------------------------------------------------


def canonical_query_value(value: Any, policy: dict[str, Any] | None = None, path: str = "") -> Any:
    """Exact replica of Webstone query_contract.canonical()."""
    policy = policy or {}
    overrides = policy.get("paths", {}).get(path, {})
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float, Decimal)):
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError("Non-finite number")
        return ("number", number)
    if isinstance(value, str):
        mode = overrides.get("text", policy.get("text", "whitespace"))
        return ("string", " ".join(value.split()) if mode == "whitespace" else value)
    if isinstance(value, dict):
        return (
            "object",
            tuple(
                (
                    k,
                    canonical_query_value(
                        v, policy, path + "/" + k.replace("~", "~0").replace("/", "~1")
                    ),
                )
                for k, v in sorted(value.items())
            ),
        )
    if isinstance(value, list):
        items = [canonical_query_value(it, policy, f"{path}/{i}") for i, it in enumerate(value)]
        mode = overrides.get("array", "ordered")
        return ("array", frozenset(Counter(items).items()) if mode == "unordered" else tuple(items))
    raise ValueError(f"Unsupported type: {type(value)}")


def _basic_schema_valid(schema: dict[str, Any], value: Any) -> bool:
    """Lightweight recursive JSON Schema checker when jsonschema is unavailable; uses jsonschema if installed."""
    try:
        from jsonschema import Draft202012Validator

        return not any(Draft202012Validator(schema).iter_errors(value))
    except ImportError:
        pass
    t = schema.get("type")
    if t is not None:
        allowed = [t] if isinstance(t, str) else list(t)
        ok = False
        for typ in allowed:
            if typ == "null" and value is None:
                ok = True
            elif typ == "boolean" and isinstance(value, bool):
                ok = True
            elif typ == "integer" and isinstance(value, int) and not isinstance(value, bool):
                ok = True
            elif typ == "number" and isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
                ok = True
            elif typ == "string" and isinstance(value, str):
                ok = True
            elif typ == "array" and isinstance(value, list):
                ok = True
            elif typ == "object" and isinstance(value, dict):
                ok = True
        if not ok:
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if isinstance(value, dict):
        req = schema.get("required", [])
        if any(k not in value for k in req):
            return False
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False and any(k not in props for k in value):
            return False
        for k, sub in props.items():
            if k in value and not _basic_schema_valid(sub, value[k]):
                return False
    elif isinstance(value, list) and "items" in schema and isinstance(schema["items"], dict):
        for it in value:
            if not _basic_schema_valid(schema["items"], it):
                return False
    return True


def score_web_extract_catalog(
    catalog: dict[str, Any],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score LexBench-Web-Extract predictions keyed by f'{page_id}::{query_id}'."""
    total_q = 0
    accepted_q = 0
    schema_ok_q = 0
    total_p = 0
    all_correct_p = 0
    page_accs: list[float] = []
    errors: list[dict[str, Any]] = []

    for page in catalog["pages"]:
        pid = page["id"]
        qs = page["queries"]
        total_p += 1
        p_ok = 0
        for q in qs:
            total_q += 1
            key = f"{pid}::{q['id']}"
            pred = predictions.get(key)
            s_ok = pred is not None and _basic_schema_valid(q["schema"], pred)
            if s_ok:
                schema_ok_q += 1
            try:
                c_ok = pred is not None and canonical_query_value(pred, q.get("equality")) == canonical_query_value(
                    q["answer"], q.get("equality")
                )
            except Exception:
                c_ok = False
            acc = s_ok and c_ok
            if acc:
                accepted_q += 1
                p_ok += 1
            else:
                errors.append({"key": key, "schema_valid": s_ok, "content_equal": c_ok, "gold": q["answer"], "pred": pred})
        page_accs.append(p_ok / len(qs) if qs else 1.0)
        if p_ok == len(qs):
            all_correct_p += 1

    return {
        "benchmark": "lexbench-web-extract",
        "pages": total_p,
        "queries": total_q,
        "query_accuracy": accepted_q / max(1, total_q) * 100.0,
        "query_accepted_count": f"{accepted_q}/{total_q}",
        "schema_valid_rate": schema_ok_q / max(1, total_q) * 100.0,
        "page_avg_query_accuracy": sum(page_accs) / max(1, len(page_accs)) * 100.0,
        "page_all_correct": all_correct_p / max(1, total_p) * 100.0,
        "page_all_correct_count": f"{all_correct_p}/{total_p}",
        "errors": errors,
    }


def self_test(stage_root: Path, web_extract_defs: Path) -> None:
    """Verify 100% Gold pass and exact denominator counts on all 3 benchmarks."""
    zyte_cases = load_zyte(stage_root / "zyte/extracted")
    assert len(zyte_cases) == 140
    z_gold = {
        c.id: {
            "price": c.source_qualified_reference.get("price", [None])[0],
            "sku": c.source_qualified_reference.get("sku", [None])[0],
            "availability": c.source_qualified_reference.get("availability", [None])[0],
        }
        for c in zyte_cases
    }
    zr = score_zyte(zyte_cases, z_gold, view="source_qualified")
    assert zr["page_exact"] == 100.0 and zr["null_count"] == "6/6", zr
    print(f"[OK] Zyte-140 gold check: page_exact={zr['page_exact']:.2f}%, null={zr['null_count']}")

    swde_cases = load_swde(stage_root / "swde/inputs.jsonl", stage_root / "swde/groundtruth_extracted")
    assert len(swde_cases) == 800
    s_gold = {c.id: c.values for c in swde_cases}
    sr = score_swde(swde_cases, s_gold, text_matching="whitespace", exclude_unavailable=True)
    assert abs(sr["page_hit_macro_f1"] - 1.0) < 1e-4 and sr["page_exact_count"] == "740/740", sr
    print(
        f"[OK] SWDE-800 gold check: page_hit_f1={sr['page_hit_macro_f1']:.4f}, "
        f"page_exact={sr['page_exact_count']}, null={sr['null_count']}"
    )

    live_cat = json.loads((web_extract_defs / "live.json").read_text(encoding="utf-8"))
    w_gold = {f"{p['id']}::{q['id']}": q["answer"] for p in live_cat["pages"] for q in p["queries"]}
    wr = score_web_extract_catalog(live_cat, w_gold)
    assert wr["query_accuracy"] == 100.0 and wr["page_all_correct"] == 100.0, wr
    print(
        f"[OK] LexBench-Web-Extract (live) gold check: query_acc={wr['query_accuracy']:.2f}% "
        f"({wr['query_accepted_count']}), page_all={wr['page_all_correct_count']}"
    )


if __name__ == "__main__":
    import sys

    self_test(Path(sys.argv[1]), Path(sys.argv[2]))
