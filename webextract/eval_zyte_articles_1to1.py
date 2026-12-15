"""1:1 Official Zyte Article Extraction Benchmark Evaluation (ALL 181 pages, arXiv:2502.02167 Table VIII).

Runs pure Qwen4-35B-A3B RDM (`article_body_rdm.py`) on all 181 pages of
`scrapinghub/article-extraction-benchmark` and scores directly with its bundled official `evaluate.py`
(`string_shingle_matching` 4-gram F1 / Precision / Recall / Accuracy) for exact 1:1 comparison against
Zyte AE (0.97), Diffbot (0.95), Trafilatura (0.95), MarkupLM-EN (0.95), DOM-LM (0.94), Newspaper3k (0.93),
MarkupLM (0.89), and XLM-RoBERTa (0.87).
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

from webextract.article_body_rdm import extract_article_body_rdm
from webextract.client import DualSystemClient
from webextract.rdm_extractor import extract_s2_fullpage

ARTICLE_BODY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "articleBody": {
            "type": "string",
            "description": "Complete verbatim main article body text of the webpage, excluding navigation, ads, related articles, comments, and footer.",
        }
    },
    "required": ["articleBody"],
}


def _load_official_eval(repo_dir: Path):
    spec = importlib.util.spec_from_file_location("zyte_article_official_eval", str(repo_dir / "evaluate.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def run_zyte_articles(
    endpoints: list[str],
    repo_dir: Path,
    out_dir: Path,
    concurrency: int,
    mode: str = "rdm",
    s2_model: str = "Qwen/Qwen4-35B-A3B",
) -> dict[str, Any]:
    gt: dict[str, dict[str, Any]] = json.loads((repo_dir / "ground-truth.json").read_text(encoding="utf-8"))
    eval_mod = _load_official_eval(repo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = DualSystemClient(endpoints, s2_model=s2_model, max_inflight_per_endpoint=32, timeout=180.0)
    sem = asyncio.Semaphore(concurrency)
    preds: dict[str, dict[str, str]] = {}
    traces: dict[str, Any] = {}
    done = 0
    t0 = time.perf_counter()

    async def handle(key: str, rec: dict[str, Any]) -> None:
        nonlocal done
        gz_path = repo_dir / "html" / f"{key}.html.gz"
        raw_path = repo_dir / "html" / f"{key}.html"
        if gz_path.exists():
            raw_html = gzip.decompress(gz_path.read_bytes()).decode("utf-8", errors="replace")
        elif raw_path.exists():
            raw_html = raw_path.read_text(encoding="utf-8", errors="replace")
        else:
            raw_html = ""
        url = rec.get("url", "")
        async with sem:
            t_p = time.perf_counter()
            try:
                if mode == "s2_fullpage":
                    res_s2 = await extract_s2_fullpage(
                        client, f"zart_{key[:12]}", raw_html, url, ARTICLE_BODY_SCHEMA, max_chars=24000, max_tokens=4096
                    )
                    body, tr = str(res_s2.get("articleBody") or "").strip(), {"mode": "s2_fullpage"}
                else:
                    body, tr = await extract_article_body_rdm(client, f"zart_{key[:12]}", raw_html, url=url)
            except Exception as e:
                body, tr = "", {"error": str(e)[:200]}
            preds[key] = {"articleBody": body}
            traces[key] = {**tr, "elapsed_s": round(time.perf_counter() - t_p, 3)}
            done += 1
            if done % 30 == 0 or done == len(gt):
                print(f"[ZYTE-ARTICLES-181] progress {done}/{len(gt)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    try:
        await asyncio.gather(*(handle(k, v) for k, v in gt.items()))
    finally:
        usage = client.summary()
        await client.close()

    wall = time.perf_counter() - t0
    metrics = eval_mod.evaluate(gt, preds, n_bootstrap=1000)
    clean_metrics = {k: v for k, v in metrics.items() if k != "tp_fp_fns"}
    summary = {
        "benchmark": "zyte_article_extraction_181_official",
        "scorer": "scrapinghub/article-extraction-benchmark/evaluate.py (official 4-gram shingle F1)",
        "pages": len(gt),
        "wall_seconds": round(wall, 2),
        "f1": round(clean_metrics["f1"] * 100.0, 2),
        "f1_std": round(clean_metrics["f1_std"] * 100.0, 2),
        "precision": round(clean_metrics["precision"] * 100.0, 2),
        "recall": round(clean_metrics["recall"] * 100.0, 2),
        "accuracy": round(clean_metrics["accuracy"] * 100.0, 2),
        "raw_metrics": clean_metrics,
        "usage": usage,
    }
    (out_dir / "zyte_articles_181_preds.json").write_text(json.dumps(preds, ensure_ascii=False))
    (out_dir / "zyte_articles_181_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[ZYTE-ARTICLES-181 DONE] F1={summary['f1']:.2f}% (±{summary['f1_std']:.2f}) | "
        f"P={summary['precision']:.2f}% R={summary['recall']:.2f}% Acc={summary['accuracy']:.2f}% | wall={wall:.1f}s",
        flush=True,
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="+", required=True)
    ap.add_argument("--repo-dir", type=Path, default=Path("./data/planb_official_datasets/article-extraction-benchmark"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--mode", choices=["rdm", "s2_fullpage"], default="rdm")
    ap.add_argument("--s2-model", default="Qwen/Qwen4-35B-A3B")
    args = ap.parse_args()
    await run_zyte_articles(args.endpoints, args.repo_dir, args.out_dir, args.concurrency, args.mode, args.s2_model)


if __name__ == "__main__":
    asyncio.run(main())
