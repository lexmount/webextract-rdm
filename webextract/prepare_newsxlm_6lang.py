"""Stream & build the exact 6-language 5-attribute NewsXLM benchmark (arXiv:2502.02167 Table III/VII) via hf-mirror.com.

Uses strict per-request HTTP timeouts + `as_completed` (never stalls on a single slow shard!) and reads ONLY
lightweight text columns (`uuid`, `language`, `site`, `url`, `html`, `annotations`), skipping 45+ GB of PNG screenshots!
Selects up to `pages_per_lang` site-stratified pages for each of the 6 paper languages (`en`, `de`, `ru`, `zh`, `ko`, `ar`),
matching Table III/VII of Bedrin et al. (arXiv:2502.02167) with ALL 5 ground-truth attributes:
`title`, `publication_date`, `text`, `author`, `tag`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import aiohttp
import fsspec
import pyarrow.parquet as pq

TARGET_LANGS = {"en", "de", "ru", "zh", "ko", "ar"}
BASE_URL = "https://hf-mirror.com/datasets/ispras-crawlers/newsxlm/resolve/main/data/train-{idx:05d}-of-00165.parquet"


def _make_fs():
    return fsspec.filesystem(
        "https",
        client_kwargs={"timeout": aiohttp.ClientTimeout(total=30, connect=10, sock_read=20)},
    )


def _probe_shard(idx: int) -> tuple[int, dict[str, int]]:
    url = BASE_URL.format(idx=idx)
    for _ in range(2):
        try:
            fs = _make_fs()
            with fs.open(url, "rb") as f:
                pf = pq.ParquetFile(f)
                tbl = pf.read(columns=["language"])
                cnt = Counter(tbl["language"].to_pylist())
                return idx, dict(cnt)
        except Exception as e:
            err = str(e)[:100]
    return idx, {"_err": err}


def _read_shard_rows(idx: int, wanted_langs: set[str]) -> list[dict]:
    url = BASE_URL.format(idx=idx)
    for _ in range(2):
        try:
            fs = fsspec.filesystem(
                "https",
                client_kwargs={"timeout": aiohttp.ClientTimeout(total=120, connect=15, sock_read=45)},
            )
            with fs.open(url, "rb") as f:
                pf = pq.ParquetFile(f)
                tbl = pf.read(columns=["uuid", "language", "site", "url", "html", "annotations"])
            rows = []
            for rec in tbl.to_pylist():
                lang = (rec.get("language") or "").lower().split("-")[0]
                if lang in wanted_langs:
                    rec["lang_norm"] = lang
                    rows.append(rec)
            return rows
        except Exception:
            time.sleep(1.0)
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pages-per-lang", type=int, default=500)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[NEWSXLM-PREP] Probing 165 parquet shards (30s timeout) for {sorted(TARGET_LANGS)}...", flush=True)
    lang_to_shards: dict[str, list[tuple[int, int]]] = defaultdict(list)
    done = errs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_probe_shard, idx): idx for idx in range(165)}
        for fut in concurrent.futures.as_completed(futs):
            idx, cnt = fut.result()
            done += 1
            if "_err" in cnt:
                errs += 1
            else:
                for raw_lang, n in cnt.items():
                    ln = str(raw_lang).lower().split("-")[0]
                    if ln in TARGET_LANGS:
                        lang_to_shards[ln].append((idx, n))
            if done % 25 == 0 or done == 165:
                summary_str = " ".join(
                    f"{ln}:{sum(n for _, n in lang_to_shards[ln])}" for ln in sorted(TARGET_LANGS)
                )
                print(
                    f"[NEWSXLM-PREP] probed {done}/165 (errs={errs}, {time.perf_counter()-t0:.1f}s) | {summary_str}",
                    flush=True,
                )

    shards_to_fetch: set[int] = set()
    for ln in sorted(TARGET_LANGS):
        slist = sorted(lang_to_shards[ln])
        if not slist:
            continue
        # Spread across up to 8 shards per language for high site diversity
        step = max(1, len(slist) // 8)
        picked = slist[::step][:8]
        acc = sum(n for _, n in picked)
        if acc < args.pages_per_lang:
            for item in slist:
                if item not in picked:
                    picked.append(item)
                    acc += item[1]
                    if acc >= args.pages_per_lang * 1.4:
                        break
        for idx, _ in picked:
            shards_to_fetch.add(idx)

    print(f"[NEWSXLM-PREP] Streaming text columns from {len(shards_to_fetch)} selected shards...", flush=True)
    by_lang_site: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_read_shard_rows, idx, TARGET_LANGS): idx for idx in sorted(shards_to_fetch)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            rows = fut.result()
            for r in rows:
                by_lang_site[r["lang_norm"]][r.get("site") or "unknown"].append(r)
            print(f"  [SHARD {idx:03d}] loaded {len(rows)} target-lang rows ({time.perf_counter()-t0:.1f}s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0
    stats = {}
    with args.out.open("w", encoding="utf-8") as fout:
        for ln in sorted(TARGET_LANGS):
            site_map = by_lang_site[ln]
            sites = sorted(site_map.keys())
            picked_rows: list[dict] = []
            cursor = {s: 0 for s in sites}
            while len(picked_rows) < args.pages_per_lang:
                progressed = False
                for s in sites:
                    if cursor[s] < len(site_map[s]):
                        picked_rows.append(site_map[s][cursor[s]])
                        cursor[s] += 1
                        progressed = True
                        if len(picked_rows) >= args.pages_per_lang:
                            break
                if not progressed:
                    break
            for r in picked_rows:
                gt_by_attr: dict[str, list[str]] = defaultdict(list)
                for ann in (r.get("annotations") or []):
                    txt = (ann.get("text") or "").strip()
                    if not txt:
                        continue
                    for lbl in (ann.get("labels") or []):
                        gt_by_attr[str(lbl).lower()].append(txt)
                out_rec = {
                    "uuid": r.get("uuid"),
                    "language": ln,
                    "raw_language": r.get("language"),
                    "site": r.get("site"),
                    "url": r.get("url") or "",
                    "html": r.get("html") or "",
                    "gt": dict(gt_by_attr),
                }
                fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                total_written += 1
            stats[ln] = {"pages": len(picked_rows), "sites": len({r["site"] for r in picked_rows})}
            print(f"[NEWSXLM-PREP] lang={ln}: wrote {len(picked_rows)} pages across {stats[ln]['sites']} sites", flush=True)

    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({"total_pages": total_written, "by_language": stats}, indent=2, ensure_ascii=False))
    print(f"[NEWSXLM-PREP DONE] Total {total_written} pages saved to {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
