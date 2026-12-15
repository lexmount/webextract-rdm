"""1:1 Full Official WebSRC-dev Evaluation (ALL 913 pages / 52,826 QAs / 10 official held-out dev sites).

Scoring is 100% mathematically identical to official X-LANCE/WebSRC-Baseline `src/utils_evaluate.py`:
  - compute_exact (SQuAD normalized EM)
  - compute_f1 (SQuAD normalized token F1)
  - compute_pos (official DOM ancestor `tid` Jaccard Path Overlap Score + exact yes/no virtual tag rule)
Runs across all 4 TP=2 Qwen4-35B-A3B instances on gpu-host with page-sticky routing & high prefix-cache reuse.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lxml import html as lhtml

from webextract.client import DualSystemClient
from webextract.micro_span_s1 import decide_tournament_16, refine_span_s1
from webextract.parser import norm_ws, parse_html
from webextract.rdm_extractor import (
    ABSENT_OPTION,
    _build_swde_field_candidates,
    _format_block_state,
    _parse_json_lenient,
    _query_terms,
)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_YN_Q_RE = re.compile(r"^\s*(is|are|was|were|does|do|did|can|could|has|have|had|will|would|should)\b", re.I)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def compute_exact_f1(a_gold: str, a_pred: str) -> tuple[float, float]:
    gn = normalize_answer(a_gold)
    pn = normalize_answer(a_pred)
    em = 1.0 if gn == pn else 0.0
    gt, pt = gn.split(), pn.split()
    if not gt or not pt:
        return em, float(gt == pt)
    common = Counter(gt) & Counter(pt)
    n_same = sum(common.values())
    if n_same == 0:
        return em, 0.0
    prec = n_same / len(pt)
    rec = n_same / len(gt)
    return em, 2.0 * prec * rec / (prec + rec)


def build_dom_pos_index(raw_html: str) -> tuple[dict[int, set[str]], int]:
    """Precompute exact ancestor `tid` sets matching X-LANCE/WebSRC-Baseline utils_evaluate.py `compute_pos`."""
    try:
        root = lhtml.fromstring(raw_html)
    except Exception:
        return {}, 0
    tid_to_anc: dict[int, set[str]] = {}
    max_tid = 0
    for elem in root.iter():
        if not isinstance(elem.tag, str):
            continue
        t_raw = elem.attrib.get("tid")
        if t_raw is None:
            continue
        try:
            t_int = int(t_raw)
        except (TypeError, ValueError):
            continue
        if t_int > max_tid:
            max_tid = t_int
        anc = {str(t_int)}
        if elem.tag.lower() != "html":
            p = elem.getparent()
            while p is not None:
                pt = p.attrib.get("tid") if isinstance(p.tag, str) else None
                if pt is not None:
                    try:
                        pi = int(pt)
                    except (TypeError, ValueError):
                        pi = -1
                    if pi < 2:
                        break
                    anc.add(str(pi))
                p = p.getparent()
        tid_to_anc[t_int] = anc
    return tid_to_anc, max_tid


def compute_pos_official(
    tid_to_anc: dict[int, set[str]], t_gold: int, addition: int, t_pred: list[int]
) -> float:
    """Bit-for-bit identical to X-LANCE/WebSRC-Baseline/src/utils_evaluate.py compute_pos()."""
    if t_gold not in tid_to_anc:
        if len(t_pred) != 1:
            return 0.0
        t = t_pred[0]
        e_pred = t in tid_to_anc
        e_prev = (t - 1) in tid_to_anc
        if e_pred or (addition == 1 and e_prev) or (addition == 0 and not e_prev):
            return 0.0
        return 1.0
    p_gold = tid_to_anc[t_gold]
    if not t_pred:
        return 0.0
    p: set[str] | None = None
    for t in t_pred:
        if t in tid_to_anc:
            p_pred = tid_to_anc[t]
        else:
            p_pred = {str(t)}
        p = p_pred if p is None else (p & p_pred)
    if not p:
        return 0.0
    union_len = len(p_gold | p)
    return len(p_gold & p) / union_len if union_len else 0.0


async def run_full_websrc_dev(
    endpoints: list[str],
    s2_model: str,
    websrc_release_dir: Path,
    out_dir: Path,
    concurrency: int,
    page_batch_size: int,
    max_inflight_per_endpoint: int,
    mode: str = "rdm",
) -> dict[str, Any]:
    dev_sites: list[tuple[str, str]] = []
    with (websrc_release_dir / "dataset_split.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "dev":
                dev_sites.append((r["domain"], "{:02d}".format(int(r["website"]))))

    pages_work: list[tuple[str, str, str, Path, list[dict[str, Any]]]] = []
    for dom, site in sorted(dev_sites):
        sdir = websrc_release_dir / dom / site
        qas_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        with (sdir / "dataset.csv").open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                rid = (row.get("id") or "").strip()
                pid = rid[2:9] if len(rid) >= 9 else rid
                eid_raw = (row.get("element_id") or "-1").strip()
                ast_raw = (row.get("answer_start") or "0").strip()
                try:
                    eid_int = int(eid_raw)
                except ValueError:
                    eid_int = -1
                try:
                    ast_int = int(ast_raw)
                except ValueError:
                    ast_int = 0
                qas_by_pid[pid].append({
                    "id": rid,
                    "question": row["question"].strip(),
                    "answer": norm_ws(row["answer"]),
                    "element_id": eid_int,
                    "answer_start": ast_int,
                })
        for pid, qas in sorted(qas_by_pid.items()):
            hp = sdir / "processed_data" / f"{pid}.html"
            if hp.exists():
                pages_work.append((dom, f"{dom}/{site}", pid, hp, qas))

    tot_pages = len(pages_work)
    tot_qas_expected = sum(len(x[4]) for x in pages_work)
    print(
        f"[WEBSRC-FULL-1TO1] Loaded ALL {tot_pages} official dev pages / {tot_qas_expected} QAs across {len(dev_sites)} sites",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "websrc_full_dev_pages.jsonl"
    done_page_keys: set[str] = set()
    page_records: list[dict[str, Any]] = []
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_page_keys.add(rec["page_key"])
                page_records.append(rec)
        print(f"[WEBSRC-FULL-1TO1] Resuming with {len(done_page_keys)} already-completed pages", flush=True)

    client = DualSystemClient(
        endpoints,
        s2_model=s2_model,
        max_inflight_per_endpoint=max_inflight_per_endpoint,
    )
    sem = asyncio.Semaphore(concurrency)
    t_start = time.perf_counter()

    async def process_page(dom: str, site_key: str, pid: str, hp: Path, qas: list[dict[str, Any]]) -> dict[str, Any]:
        page_key = f"wsrc_{site_key}_{pid}"
        raw_html = hp.read_text(encoding="utf-8", errors="ignore")
        tid_to_anc, max_tid = build_dom_pos_index(raw_html)
        page = parse_html(raw_html, f"https://websrc-dev-{dom}.example/{pid}.html")
        non_cookie = [b.bid for b in page.blocks if "cookie" not in b.noise_tags]
        all_bids = non_cookie if non_cookie else [b.bid for b in page.blocks]
        all_set = set(all_bids)
        shared_state = _format_block_state(page, all_bids, max_chars=18000)
        # Build full 2D-coordinate-enriched candidate pool across ALL non-cookie blocks (zero [:10] blind truncation!)
        base_cands = _build_swde_field_candidates(
            page, all_set, dom, dom, max_opts=450, include_groups=False, is_qa=True
        )
        xpath_to_tid = {tn.xpath: tn.dom_tid for tn in page.text_nodes if tn.dom_tid}
        leaf_nodes = sorted(
            [(tn.text.lower(), tn.dom_tid) for tn in page.text_nodes if tn.dom_tid and tn.text],
            key=lambda x: len(x[0]),
        )

        def _shortlist_for_qa(qtxt: str, cap: int = 75) -> list[tuple[str, str, list[str], str]]:
            if len(base_cands) <= cap:
                return base_cands
            q_toks = _query_terms(qtxt)
            # Also retain short 1-2 char column tokens like "td", "q1", "fg", "3p", "os", "id"
            for st in re.findall(r"[A-Za-z0-9%]{1,4}", qtxt.lower()):
                if st not in ("is", "in", "of", "to", "on", "at", "by", "or", "an", "as", "do") and st not in q_toks:
                    q_toks.append(st)
            scored_c: list[tuple[int, int]] = []
            for idx, (lbl, _, vals, _) in enumerate(base_cands):
                hay = (lbl + " " + vals[0][:80]).lower()
                hits = sum(2 if f"={t}" in hay or f" {t}" in hay else 1 for t in q_toks if t in hay)
                scored_c.append((-hits, idx))
            scored_c.sort()
            keep_idx = sorted(idx for _, idx in scored_c[:cap])
            return [base_cands[i] for i in keep_idx]

        async def solve_one(qa: dict[str, Any]) -> tuple[float, float, float, int, int]:
            qtxt = qa["question"]
            gold_ans = qa["answer"]
            gold_eid = qa["element_id"]
            gold_add = qa["answer_start"]
            is_yn = bool(_YN_Q_RE.match(qtxt))
            pred_ans = ""
            pred_tid_str = ""
            err_flag = 0
            async with sem:
                try:
                    if mode == "s2_fullpage":
                        sch = (
                            {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}, "required": ["answer"]}
                            if is_yn
                            else {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
                        )
                        uprompt = f"Webpage:\n{shared_state[:14000]}\n\nQuestion: {qtxt}\n\nReturn ONLY JSON:"
                        content, _ = await client.generate_s2(
                            page_key,
                            system_prompt=(
                                "You are a precise webpage QA extractor. Answer the question with the exact shortest verbatim span "
                                "from the webpage (or 'yes'/'no' for yes/no questions). Output ONLY valid JSON matching the schema."
                            ),
                            user_prompt=uprompt,
                            json_schema=sch,
                            max_tokens=128,
                            temperature=0.0,
                            enable_thinking=False,
                        )
                        parsed = _parse_json_lenient(content)
                        if isinstance(parsed, dict) and parsed.get("answer") is not None:
                            pred_ans = norm_ws(str(parsed["answer"]))
                            pl = pred_ans.lower()
                            if pl not in ("yes", "no") and pl:
                                for nt_low, nt_tid in leaf_nodes:
                                    if pl in nt_low:
                                        pred_tid_str = nt_tid
                                        break
                    elif is_yn:
                        # D1 Pure-S1 Zero-Generation Yes/No Boolean Decision (`s2_calls = 0`!)
                        yn_opts = [
                            "no — false, contradicted, or not supported by the webpage facts",
                            "yes — explicitly true and supported by the webpage facts",
                        ]
                        r_yn = await client.decide(
                            page_key,
                            kind="choice",
                            state=shared_state,
                            question=f"Answer this yes/no question strictly based on the webpage: {qtxt}",
                            options=yn_opts,
                        )
                        pred_ans = "yes" if int(r_yn["choice_index"]) == 1 else "no"
                    else:
                        # Pure-S1 Global 2D-Coordinate Node Selection + Layer 2.5 Adaptive Micro-Span Cutter (`s2_calls = 0`!):
                        qa_cands = _shortlist_for_qa(qtxt, cap=160)
                        q_prompt = (
                            f"Select the DOM node (using table row/col labels when applicable) that contains "
                            f"the exact answer to: {qtxt} Pick NONE if absent."
                        )
                        chosen_item: tuple[str, str, list[str], str] | None = None
                        if qa_cands:
                            r_qa = await client.decide(
                                page_key,
                                kind="choice",
                                state=shared_state,
                                question=q_prompt,
                                options=[ABSENT_OPTION] + [c[0] for c in qa_cands],
                            )
                            ci_qa = int(r_qa["choice_index"])
                            if ci_qa > 0:
                                chosen_item = qa_cands[ci_qa - 1]

                        if chosen_item is not None:
                            chosen_lbl, _, vals, chosen_xp = chosen_item
                            raw_val = vals[0]
                            pred_tid_str = xpath_to_tid.get(chosen_xp, "")
                            pred_ans = await refine_span_s1(
                                client,
                                page_key,
                                chosen_text=raw_val,
                                node_label_ctx=chosen_lbl[:110],
                                query=qtxt,
                                is_qa=True,
                            )
                except Exception:
                    err_flag = 1

            em, f1 = compute_exact_f1(gold_ans, pred_ans)
            pl_clean = normalize_answer(pred_ans)
            if pl_clean == "yes" and is_yn:
                t_pred = [max_tid + 2]
            elif pl_clean == "no" and is_yn:
                t_pred = [max_tid + 1]
            elif pred_tid_str:
                try:
                    t_pred = [int(pred_tid_str)]
                except ValueError:
                    t_pred = [-1]
            else:
                t_pred = [-1]
            pos = compute_pos_official(tid_to_anc, gold_eid, gold_add, t_pred)
            strict_hit = 1 if (gold_eid >= 0 and t_pred == [gold_eid]) else 0
            return em, f1, pos, strict_hit, err_flag

        results: list[tuple[float, float, float, int, int]] = []
        if qas:
            first_res = await solve_one(qas[0])
            results.append(first_res)
            if len(qas) > 1:
                rest = await asyncio.gather(*(solve_one(q) for q in qas[1:]))
                results.extend(rest)

        n_q = len(results)
        return {
            "page_key": page_key,
            "domain": dom,
            "site": site_key,
            "n_qas": n_q,
            "sum_em": sum(x[0] for x in results),
            "sum_f1": sum(x[1] for x in results),
            "sum_pos": sum(x[2] for x in results),
            "sum_strict_tid": sum(x[3] for x in results),
            "errors": sum(x[4] for x in results),
        }

    remaining = [x for x in pages_work if f"wsrc_{x[1]}_{x[2]}" not in done_page_keys]
    page_sem = asyncio.Semaphore(page_batch_size)
    write_lock = asyncio.Lock()
    completed_this_run = 0
    try:
        with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
            async def run_and_log(item: tuple[str, str, str, Path, list[dict[str, Any]]]) -> None:
                nonlocal completed_this_run
                async with page_sem:
                    rec = await process_page(*item)
                async with write_lock:
                    page_records.append(rec)
                    ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ckpt_f.flush()
                    completed_this_run += 1
                    done_p = len(page_records)
                    if done_p % 25 == 0 or done_p == tot_pages:
                        tot_q = sum(r["n_qas"] for r in page_records)
                        em_now = 100.0 * sum(r["sum_em"] for r in page_records) / max(1, tot_q)
                        f1_now = 100.0 * sum(r["sum_f1"] for r in page_records) / max(1, tot_q)
                        pos_now = 100.0 * sum(r["sum_pos"] for r in page_records) / max(1, tot_q)
                        errs_now = sum(r["errors"] for r in page_records)
                        dt = time.perf_counter() - t_start
                        q_run = sum(r["n_qas"] for r in page_records[-completed_this_run:])
                        qps = q_run / max(1.0, dt)
                        eta_m = (tot_qas_expected - tot_q) / max(1.0, qps) / 60.0
                        print(
                            f"[WEBSRC-FULL] pages {done_p}/{tot_pages} | QAs {tot_q}/{tot_qas_expected} | "
                            f"EM={em_now:.2f}% F1={f1_now:.2f}% POS={pos_now:.2f}% | errs={errs_now} | "
                            f"{qps:.1f} QA/s | elapsed={dt/60:.1f}m ETA={eta_m:.1f}m",
                            flush=True,
                        )

            await asyncio.gather(*(run_and_log(x) for x in remaining))
    finally:
        usage = client.summary()
        await client.close()

    wall = time.perf_counter() - t_start
    tot_q = sum(r["n_qas"] for r in page_records)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in page_records:
        by_dom[r["domain"]].append(r)
        by_site[r["site"]].append(r)

    em_final = round(100.0 * sum(r["sum_em"] for r in page_records) / max(1, tot_q), 2)
    f1_final = round(100.0 * sum(r["sum_f1"] for r in page_records) / max(1, tot_q), 2)
    pos_final = round(100.0 * sum(r["sum_pos"] for r in page_records) / max(1, tot_q), 2)
    summary = {
        "benchmark": "websrc_dev_full_1to1_official",
        "scorer": "X-LANCE/WebSRC-Baseline utils_evaluate.py (EM + Token-F1 + Official Ancestor-Jaccard POS)",
        "dev_sites": len(dev_sites),
        "pages_evaluated": len(page_records),
        "qas_evaluated": tot_q,
        "wall_seconds": round(wall, 2),
        "EM": em_final,
        "F1": f1_final,
        "POS": pos_final,
        "errors": sum(r["errors"] for r in page_records),
        "by_domain": {
            d: {
                "pages": len(v),
                "qas": sum(x["n_qas"] for x in v),
                "EM": round(100.0 * sum(x["sum_em"] for x in v) / max(1, sum(x["n_qas"] for x in v)), 2),
                "F1": round(100.0 * sum(x["sum_f1"] for x in v) / max(1, sum(x["n_qas"] for x in v)), 2),
                "POS": round(100.0 * sum(x["sum_pos"] for x in v) / max(1, sum(x["n_qas"] for x in v)), 2),
            }
            for d, v in sorted(by_dom.items())
        },
        "by_site": {
            s: {
                "pages": len(v),
                "qas": sum(x["n_qas"] for x in v),
                "EM": round(100.0 * sum(x["sum_em"] for x in v) / max(1, sum(x["n_qas"] for x in v)), 2),
                "F1": round(100.0 * sum(x["sum_f1"] for x in v) / max(1, sum(x["n_qas"] for x in v)), 2),
                "POS": round(100.0 * sum(x["sum_pos"] for x in v) / max(1, sum(x["n_qas"] for x in v)), 2),
            }
            for s, v in sorted(by_site.items())
        },
        "usage": usage,
    }
    (out_dir / "websrc_dev_full_1to1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[WEBSRC-FULL-DONE] ALL {len(page_records)} pages / {tot_q} QAs: "
        f"EM={em_final:.2f}% | F1={f1_final:.2f}% | POS={pos_final:.2f}% | wall={wall/60:.1f}m",
        flush=True,
    )
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="+", required=True)
    ap.add_argument("--s2-model", default="jev-s2-extract")
    ap.add_argument("--websrc-release-dir", type=Path, default=Path("./data/clean_public_data/websrc/extracted/release"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--page-batch-size", type=int, default=16)
    ap.add_argument("--max-inflight-per-endpoint", type=int, default=32)
    ap.add_argument("--mode", choices=["rdm", "s2_fullpage"], default="rdm")
    args = ap.parse_args()
    await run_full_websrc_dev(
        args.endpoints,
        args.s2_model,
        args.websrc_release_dir,
        args.out_dir,
        args.concurrency,
        args.page_batch_size,
        args.max_inflight_per_endpoint,
        args.mode,
    )


if __name__ == "__main__":
    asyncio.run(main())
