"""1:1 Official NewsXLM 5-Attribute Multilingual Evaluation (arXiv:2502.02167 Section VII-A & Table VII).

Evaluates ALL 5 paper attributes (`title`, `publication_date`, `text`, `author`, `tag`) across the 6 paper languages
(`en`, `de`, `ru`, `zh`, `ko`, `ar`) using the EXACT Section VII-A evaluation metric:
  - `title` and `text`: bag of 4-grams F1 (`string_shingle_matching`, identical to Zyte Articles benchmark)
  - `author` and `tag`: set of individual values F1 (lowercase + strip normalization)
  - `publication_date`: normalized via `dateparser` F1 (YYYY-MM-DD match, fallback normalized string)
  - Averaged across pages per attribute & per language -> direct 1:1 hard comparison vs DOM-LM (0.774),
    MarkupLM-EN (0.762), XLM-RoBERTa (0.696), MarkupLM (0.672), Trafilatura (0.512), Newspaper3k (0.508).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import dateparser

from webextract.article_body_rdm import extract_article_body_rdm
from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_rdm_hybrid, extract_s2_fullpage

_TOKEN_RE = re.compile(r"\w+", re.UNICODE | re.MULTILINE | re.IGNORECASE | re.DOTALL)


def _shingle_f1(true_text: str, pred_text: str, n: int = 4) -> tuple[float, float, float]:
    """Exact 4-gram bag matching F1 from scrapinghub/article-extraction-benchmark/evaluate.py & arXiv:2502.02167 VII-A."""
    def ngrams(s: str) -> Counter:
        toks = _TOKEN_RE.findall((s or "").lower())
        if not toks:
            return Counter()
        return Counter(tuple(toks[i : i + n]) for i in range(0, max(1, len(toks) - n + 1)))

    ts = ngrams(true_text)
    ps = ngrams(pred_text)
    if not ts and not ps:
        return 1.0, 1.0, 1.0
    if not ts or not ps:
        return 0.0, 0.0, 0.0
    tp = sum(min(ts[k], ps[k]) for k in (set(ts) & set(ps)))
    fp = sum(max(0, ps[k] - ts.get(k, 0)) for k in ps)
    fn = sum(max(0, ts[k] - ps.get(k, 0)) for k in ts)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def _set_f1(true_vals: list[str], pred_vals: list[str]) -> tuple[float, float, float]:
    """Exact lowercase + strip set F1 for Author and Tag (arXiv:2502.02167 VII-A)."""
    ts = {" ".join(v.lower().split()) for v in true_vals if v and v.strip()}
    ps = {" ".join(v.lower().split()) for v in pred_vals if v and v.strip()}
    if not ts and not ps:
        return 1.0, 1.0, 1.0
    if not ts or not ps:
        return 0.0, 0.0, 0.0
    tp = len(ts & ps)
    p = tp / len(ps)
    r = tp / len(ts)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def _norm_date(s: str, lang: str) -> str:
    s_clean = " ".join((s or "").strip().split())
    if not s_clean:
        return ""
    try:
        dt = dateparser.parse(s_clean, languages=[lang, "en"] if lang else None)
        if dt is not None:
            return dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        dt = dateparser.parse(s_clean)
        if dt is not None:
            return dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return s_clean.lower()


def _date_f1(true_vals: list[str], pred_vals: list[str], lang: str) -> tuple[float, float, float]:
    ts = {_norm_date(v, lang) for v in true_vals if v and v.strip()}
    ps = {_norm_date(v, lang) for v in pred_vals if v and v.strip()}
    ts.discard("")
    ps.discard("")
    if not ts and not ps:
        return 1.0, 1.0, 1.0
    if not ts or not ps:
        return 0.0, 0.0, 0.0
    tp = len(ts & ps)
    p = tp / len(ps)
    r = tp / len(ts)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


META_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": ["string", "null"], "description": "Main headline / title of the news article"},
        "publication_date": {"type": ["string", "null"], "description": "Publication date / timestamp of the news article"},
        "author": {"type": "array", "items": {"type": "string"}, "description": "Author name(s) / byline of the news article"},
        "tag": {"type": "array", "items": {"type": "string"}, "description": "Topic tags / keywords / categories of the news article"},
    },
    "required": ["title", "publication_date", "author", "tag"],
}


async def run_newsxlm_full(
    endpoints: list[str],
    data_jsonl: Path,
    out_dir: Path,
    concurrency: int,
    max_inflight_per_endpoint: int,
    mode: str = "rdm",
    s2_model: str = "Qwen/Qwen4-35B-A3B",
) -> dict[str, Any]:
    rows = [json.loads(line) for line in data_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "newsxlm_full_5attr_pages.jsonl"

    done_by_uuid: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_uuid[rec["uuid"]] = rec
        print(f"[NEWSXLM-5ATTR] Resuming with {len(done_by_uuid)} already-completed pages", flush=True)

    print(f"[NEWSXLM-5ATTR-1TO1] Loaded {len(rows)} multilingual pages (ALL 5 attributes: title, date, text, author, tag)", flush=True)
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

    async def process_page(r: dict[str, Any]) -> None:
        nonlocal done_new
        uid = r["uuid"]
        lang = r["language"]
        url = r.get("url") or f"https://{r.get('site','news')}.example/{uid}"
        raw_html = r.get("html") or ""
        gt = r.get("gt") or {}
        page_key = f"nxlm_{uid[:16]}"

        full_schema_s2 = {
            "type": "object",
            "properties": {
                **META_SCHEMA["properties"],
                "articleBody": {
                    "type": "string",
                    "description": "Complete verbatim main news article body text, excluding navigation, ads, related articles, comments, and footer.",
                },
            },
            "required": list(META_SCHEMA["properties"].keys()) + ["articleBody"],
        }
        async with sem:
            if mode == "s2_fullpage":
                try:
                    full_raw = await extract_s2_fullpage(
                        client, page_key, raw_html, url, full_schema_s2, max_chars=24000, max_tokens=4096
                    )
                except Exception:
                    full_raw = {}
                meta_raw = full_raw if isinstance(full_raw, dict) else {}
                body_text = str(meta_raw.get("articleBody") or "").strip()
            else:
                try:
                    meta_raw, _ = await extract_rdm_hybrid(
                        client, page_key, raw_html, url, META_SCHEMA, query="", allow_s2_span=False, s1_thinking="off"
                    )
                except Exception:
                    meta_raw = {}
                try:
                    body_text, _ = await extract_article_body_rdm(client, page_key, raw_html, url=url)
                except Exception:
                    body_text = ""

        # Normalize predictions
        pred_title = str(meta_raw.get("title") or "").strip() if meta_raw.get("title") else ""
        pred_date_v = meta_raw.get("publication_date")
        pred_dates = [str(pred_date_v).strip()] if pred_date_v else []
        pred_authors = meta_raw.get("author") if isinstance(meta_raw.get("author"), list) else ([str(meta_raw["author"])] if meta_raw.get("author") else [])
        pred_tags = meta_raw.get("tag") if isinstance(meta_raw.get("tag"), list) else ([str(meta_raw["tag"])] if meta_raw.get("tag") else [])

        # Ground truth per attribute (join multi-node text/title with space in DOM order)
        gt_title = " ".join(gt.get("title") or [])
        gt_text = " ".join(gt.get("text") or [])
        gt_dates = gt.get("publication_date") or gt.get("date") or []
        gt_authors = gt.get("author") or gt.get("authors") or []
        gt_tags = gt.get("tag") or gt.get("tags") or []

        scores: dict[str, float | None] = {}
        # Only score attributes that exist in GT or were predicted (standard per-page F1 matching Table VII)
        scores["title"] = _shingle_f1(gt_title, pred_title)[2] if (gt_title or pred_title) else None
        scores["text"] = _shingle_f1(gt_text, body_text)[2] if (gt_text or body_text) else None
        scores["publication_date"] = _date_f1(gt_dates, pred_dates, lang)[2] if (gt_dates or pred_dates) else None
        scores["author"] = _set_f1(gt_authors, [str(x) for x in pred_authors])[2] if (gt_authors or pred_authors) else None
        scores["tag"] = _set_f1(gt_tags, [str(x) for x in pred_tags])[2] if (gt_tags or pred_tags) else None

        rec = {
            "uuid": uid,
            "language": lang,
            "site": r.get("site"),
            "has_gt": {
                "title": bool(gt_title),
                "text": bool(gt_text),
                "publication_date": bool(gt_dates),
                "author": bool(gt_authors),
                "tag": bool(gt_tags),
            },
            "f1": scores,
        }
        async with write_lock:
            done_by_uuid[uid] = rec
            with ckpt_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_new += 1
            dtot = len(done_by_uuid)
            if dtot % 100 == 0 or dtot == len(rows):
                dt = time.perf_counter() - t0
                pps = done_new / max(1.0, dt)
                eta = (len(rows) - dtot) / max(0.01, pps) / 60.0
                print(f"[NEWSXLM-5ATTR] pages {dtot}/{len(rows)} | {pps:.2f} pages/s | elapsed={dt/60:.1f}m ETA={eta:.1f}m", flush=True)

    remaining = [r for r in rows if r["uuid"] not in done_by_uuid]
    try:
        await asyncio.gather(*(process_page(r) for r in remaining))
    finally:
        usage = client.summary()
        await client.close()

    # Aggregate Table VII (overall per-attribute F1 across pages) & Table V (per-language x per-attribute F1)
    attrs = ["title", "publication_date", "text", "author", "tag"]
    overall_attr: dict[str, float] = {}
    overall_attr_gt_only: dict[str, float] = {}
    by_lang: dict[str, dict[str, float]] = {}

    all_recs = list(done_by_uuid.values())
    for a in attrs:
        # Both standard (all pages where GT or pred non-empty) and GT-present-only
        vals = [rec["f1"][a] for rec in all_recs if rec["f1"].get(a) is not None]
        vals_gt = [rec["f1"][a] for rec in all_recs if rec["has_gt"].get(a) and rec["f1"].get(a) is not None]
        overall_attr[a] = round(100.0 * sum(vals) / max(1, len(vals)), 2)
        overall_attr_gt_only[a] = round(100.0 * sum(vals_gt) / max(1, len(vals_gt)), 2)

    langs = sorted({rec["language"] for rec in all_recs})
    for ln in langs:
        lrecs = [rec for rec in all_recs if rec["language"] == ln]
        by_lang[ln] = {"pages": len(lrecs)}
        for a in attrs:
            vals = [rec["f1"][a] for rec in lrecs if rec["f1"].get(a) is not None]
            by_lang[ln][a] = round(100.0 * sum(vals) / max(1, len(vals)), 2) if vals else None

    mean_5attr = round(sum(overall_attr[a] for a in attrs) / 5.0, 2)
    mean_meta4 = round(sum(overall_attr[a] for a in ["title", "publication_date", "author", "tag"]) / 4.0, 2)
    wall = time.perf_counter() - t0
    summary = {
        "benchmark": "newsxlm_full_5attr_1to1_arxiv2502",
        "scorer": "arXiv:2502.02167 Section VII-A (4-gram F1 for Title/Text, dateparser F1 for Date, lowercase set F1 for Author/Tag)",
        "languages": langs,
        "pages": len(all_recs),
        "wall_seconds": round(wall, 2),
        "overall_5attr_mean_F1": mean_5attr,
        "overall_meta4_mean_F1": mean_meta4,
        "by_attribute_F1": overall_attr,
        "by_attribute_gt_present_F1": overall_attr_gt_only,
        "by_language": by_lang,
        "usage": usage,
    }
    (out_dir / "newsxlm_full_5attr_1to1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[NEWSXLM-5ATTR-DONE] {len(all_recs)} pages ({','.join(langs)}): "
        f"5-Attr Mean F1={mean_5attr:.2f}% | Meta-4={mean_meta4:.2f}% | "
        f"Title={overall_attr['title']} Date={overall_attr['publication_date']} Text={overall_attr['text']} "
        f"Author={overall_attr['author']} Tag={overall_attr['tag']} | wall={wall/60:.1f}m",
        flush=True,
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="+", required=True)
    ap.add_argument("--data-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--max-inflight-per-endpoint", type=int, default=32)
    ap.add_argument("--mode", choices=["rdm", "s2_fullpage"], default="rdm")
    ap.add_argument("--s2-model", default="Qwen/Qwen4-35B-A3B")
    args = ap.parse_args()
    await run_newsxlm_full(
        args.endpoints,
        args.data_jsonl,
        args.out_dir,
        args.concurrency,
        args.max_inflight_per_endpoint,
        args.mode,
        args.s2_model,
    )


if __name__ == "__main__":
    asyncio.run(main())
