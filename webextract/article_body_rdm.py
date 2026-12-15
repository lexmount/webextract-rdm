"""RDM 2.0 Cross-Container Boundary-Pointer & Interior-Surgery Article Body Extractor.

Implements Decision D4 from the WebExtract-Jev 2.0 Master Spec (`s2_calls = 0`):
  1. Mixed-Content DOM Paragraph Tokenizer:
       - Captures BOTH standard `<p>/<h2>/<blockquote>/<li>` elements AND `<br>`-delimited inline text
         runs sitting directly inside mixed container `<div>/<article>/<section>` elements alongside
         nested ad/image child `<div>`s (fixing the Korean/Chinese news portal mixed-div drop!).
       - CJK/Hangul-aware minimum length threshold (retains short subheadings & dialogue quotes).
  2. Cross-Container `[p_start, p_end]` Boundary Pointer via 16-Option (`A..P`) Parallel Tournament:
       - Runs `p_start` and `p_end` tournaments in parallel on ONE byte-identical `shared_state`
         (100% vLLM Prefix Cache hit), naturally spanning sibling `<div>` containers split by ads.
  3. Interior Noise Surgery:
       - Preserves contiguous prose inside `[p_start .. p_end]` without pointwise hole-punching;
       - Runs parallel S1 `noul` ONLY on suspect interrupted blocks (ad/related/promo/high-link-density)
         and ambiguous micro-edges.
"""
from __future__ import annotations

import asyncio
import html as html_lib
import re
from dataclasses import dataclass
from typing import Any

from lxml import html as lhtml

from webextract.client import DualSystemClient
from webextract.micro_span_s1 import decide_tournament_16

_SKIP_TAGS = frozenset({
    "script", "style", "noscript", "svg", "template", "iframe", "canvas",
    "button", "select", "option", "input", "textarea", "object", "embed",
})
_PARA_TAGS = frozenset({"p", "h2", "h3", "h4", "h5", "blockquote", "pre", "li", "figcaption", "dd", "dt"})
_CONTAINER_TAGS = frozenset({"article", "main", "section", "div", "body", "td"})
_BLOCK_SPLIT_TAGS = _PARA_TAGS | _CONTAINER_TAGS | frozenset({"ul", "ol", "dl", "table", "tr", "figure", "aside", "nav", "header", "footer", "hr"})

_NOISE_HINT_RE = re.compile(
    r"(nav|menu|header|footer|sidebar|rail|cookie|consent|gdpr|banner|popup|modal|"
    r"comment|disqus|related|recommend|popular|trending|newsletter|subscribe|promo|"
    r"advert|ad[-_]|sponsor|share|social|breadcrumb|pagination|widget|author[-_]?bio|copyright)",
    re.I,
)
_INTERIOR_PROMO_RE = re.compile(
    r"(read\s+more|also\s+read|related\s+articles?|recommended\s+for\s+you|sign\s+up\s+for|"
    r"subscribe\s+to|newsletter|advertisement|sponsored|follow\s+us\s+on|share\s+this|"
    r"all\s+rights\s+reserved|copyright\s*©|点击阅读|延伸阅读|相关阅读|责任编辑|版权声明|무단\s*전재|재배포\s*금지|기자\s*=)",
    re.I,
)
_CJK_HANGUL_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_UI_NOISE_EXACT = frozenset({
    "share", "tweet", "print", "email", "copy link", "menu", "search", "home", "close",
    "skip to content", "skip to main content", "read more", "advertisement", "sponsored",
})


def _norm_ws(s: str) -> str:
    return " ".join(html_lib.unescape(s or "").replace("\xa0", " ").split())


def _is_valid_unit_text(txt: str, tag: str, link_ratio: float, noisy: bool) -> bool:
    if not txt or txt.lower() in _UI_NOISE_EXACT:
        return False
    has_cjk = bool(_CJK_HANGUL_RE.search(txt))
    if tag in ("h2", "h3", "h4", "h5", "blockquote"):
        min_len = 2 if has_cjk else 4
    else:
        min_len = 4 if has_cjk else 10
    if len(txt) < min_len:
        return False
    # Filter pure short nav links inside explicit nav/footer/header containers
    if noisy and link_ratio >= 0.85 and len(txt) < (18 if has_cjk else 45):
        return False
    return True


@dataclass
class ParaUnit:
    pid: int
    tag: str
    container_key: str
    class_hint: str
    text: str
    link_density: float
    in_noise_ancestor: bool
    char_len: int


def _extract_para_units(raw_html: str) -> tuple[str, list[ParaUnit]]:
    """Extract ordered atomic paragraph units from HTML (supporting both `<p>` and mixed `<div>+<br>` portals)."""
    try:
        doc = lhtml.fromstring(raw_html)
    except Exception:
        return "", []

    title_el = doc.find(".//title")
    title = _norm_ws(title_el.text_content()) if title_el is not None else ""
    h1_el = doc.find(".//h1")
    h1 = _norm_ws(h1_el.text_content()) if h1_el is not None else ""
    page_title = h1 or title

    body = doc.find(".//body")
    root = body if body is not None else doc

    units: list[ParaUnit] = []
    seen_noisy_dups: set[str] = set()

    def _ancestor_info(el, include_self: bool = False) -> tuple[str, bool, str]:
        p = el if include_self else el.getparent()
        ckey = "body"
        noisy = False
        chints: list[str] = []
        depth = 0
        while p is not None and depth < 12:
            if isinstance(p.tag, str):
                tl = p.tag.lower()
                cls = (p.attrib.get("class") or "") + " " + (p.attrib.get("id") or "")
                role = p.attrib.get("role") or ""
                if tl in ("nav", "footer", "aside", "header") or _NOISE_HINT_RE.search(cls + " " + role):
                    noisy = True
                if ckey == "body" and tl in _CONTAINER_TAGS and tl != "body":
                    c_tok = " ".join((p.attrib.get("class") or "").split()[:2])
                    c_id = p.attrib.get("id") or ""
                    ckey = f"{tl}#{c_id}" if c_id else (f"{tl}.{c_tok}" if c_tok else f"{tl}@{id(p)}")
                if len(chints) < 2:
                    c_id_or = p.attrib.get("id") or " ".join((p.attrib.get("class") or "").split()[:2])
                    if c_id_or:
                        chints.append(f"{tl}:{c_id_or[:30]}")
            p = p.getparent()
            depth += 1
        return ckey, noisy, " < ".join(chints)

    def _emit_unit(tag_name: str, host_el, raw_txt: str, link_chars: int, include_self_anc: bool = False) -> None:
        txt = _norm_ws(raw_txt)
        if not txt:
            return
        lratio = min(1.0, link_chars / max(1, len(txt)))
        ckey, noisy, chint = _ancestor_info(host_el, include_self=include_self_anc)
        own_cls = (host_el.attrib.get("class") or "") + " " + (host_el.attrib.get("id") or "")
        if _NOISE_HINT_RE.search(own_cls):
            noisy = True
        if not _is_valid_unit_text(txt, tag_name, lratio, noisy):
            return
        # Deduplicate repeated boilerplate/nav strings while allowing short legitimate repeated dialogue in body
        if (noisy or len(txt) >= 30) and txt in seen_noisy_dups:
            return
        seen_noisy_dups.add(txt)
        units.append(
            ParaUnit(
                pid=len(units),
                tag=tag_name,
                container_key=ckey,
                class_hint=chint,
                text=txt,
                link_density=round(lratio, 2),
                in_noise_ancestor=noisy,
                char_len=len(txt),
            )
        )

    def _extract_inline_paragraphs(el) -> list[tuple[str, int]]:
        """Extract `<br>`-split paragraphs from a leaf unit element."""
        paras: list[tuple[list[str], int]] = [([], 0)]

        def walk_inline(node, in_link: bool) -> None:
            if not isinstance(node.tag, str):
                return
            tl = node.tag.lower()
            if tl in _SKIP_TAGS:
                return
            style = (node.attrib.get("style") or "").lower().replace(" ", "")
            if "display:none" in style or "visibility:hidden" in style:
                return
            if tl == "br":
                if paras[-1][0]:
                    paras.append(([], 0))
                return
            now_link = in_link or (tl == "a")
            if node.text:
                paras[-1][0].append(node.text)
                if now_link:
                    paras[-1] = (paras[-1][0], paras[-1][1] + len(node.text.strip()))
            for ch in node:
                walk_inline(ch, now_link)
                if ch.tail:
                    paras[-1][0].append(ch.tail)
                    if now_link:
                        paras[-1] = (paras[-1][0], paras[-1][1] + len(ch.tail.strip()))

        walk_inline(el, el.tag.lower() == "a")
        return [(" ".join(chunks), lchars) for chunks, lchars in paras if chunks]

    def _has_block_child(el) -> bool:
        for ch in el:
            if isinstance(ch.tag, str) and ch.tag.lower() in _BLOCK_SPLIT_TAGS:
                return True
        return False

    def visit(el) -> None:
        if not isinstance(el.tag, str):
            return
        tl = el.tag.lower()
        if tl in _SKIP_TAGS:
            return
        style = (el.attrib.get("style") or "").lower().replace(" ", "")
        if "display:none" in style or "visibility:hidden" in style:
            return

        # Atomic paragraph/leaf container
        if (tl in _PARA_TAGS and not (tl in ("li", "blockquote", "dd") and _has_block_child(el))) or (
            tl in ("div", "section", "article", "td") and not _has_block_child(el)
        ):
            for p_txt, p_lchars in _extract_inline_paragraphs(el):
                _emit_unit(tl, el, p_txt, p_lchars, include_self_anc=(tl in _CONTAINER_TAGS))
            return

        # Mixed container (has block children AND may ALSO contain direct/inline/<br> prose runs!):
        # Flush accumulated inline runs in exact DOM reading order around every block child!
        cur_parts: list[str] = []
        cur_link_chars = 0

        def flush_buf() -> None:
            nonlocal cur_parts, cur_link_chars
            if cur_parts:
                _emit_unit(tl, el, " ".join(cur_parts), cur_link_chars, include_self_anc=True)
                cur_parts = []
                cur_link_chars = 0

        def collect_inline_node(inl, in_link: bool) -> None:
            nonlocal cur_link_chars
            if not isinstance(inl.tag, str):
                return
            itl = inl.tag.lower()
            if itl in _SKIP_TAGS:
                return
            ist = (inl.attrib.get("style") or "").lower().replace(" ", "")
            if "display:none" in ist or "visibility:hidden" in ist:
                return
            if itl == "br":
                flush_buf()
                return
            now_l = in_link or (itl == "a")
            if inl.text:
                cur_parts.append(inl.text)
                if now_l:
                    cur_link_chars += len(inl.text.strip())
            for sub in inl:
                if isinstance(sub.tag, str) and sub.tag.lower() in _BLOCK_SPLIT_TAGS:
                    flush_buf()
                    visit(sub)
                else:
                    collect_inline_node(sub, now_l)
                if sub.tail:
                    cur_parts.append(sub.tail)
                    if now_l:
                        cur_link_chars += len(sub.tail.strip())

        if el.text:
            cur_parts.append(el.text)
        for ch in el:
            if not isinstance(ch.tag, str):
                if ch.tail:
                    cur_parts.append(ch.tail)
                continue
            ctl = ch.tag.lower()
            if ctl in _SKIP_TAGS:
                if ch.tail:
                    cur_parts.append(ch.tail)
                continue
            if ctl == "br":
                flush_buf()
            elif ctl in _BLOCK_SPLIT_TAGS:
                flush_buf()
                visit(ch)
            else:
                collect_inline_node(ch, ctl == "a")
            if ch.tail:
                cur_parts.append(ch.tail)
        flush_buf()

    visit(root)
    return page_title, units


async def extract_article_body_rdm(
    client: DualSystemClient,
    page_key: str,
    raw_html: str,
    url: str = "",
    threshold: float = 0.48,
) -> tuple[str, dict[str, Any]]:
    """Extract main article body via D4 Cross-Container `[p_start, p_end]` Pointer + Interior Noise Surgery."""
    page_title, units = _extract_para_units(raw_html)
    if not units:
        return "", {"units": 0, "kept": 0}
    if len(units) == 1:
        return units[0].text, {"units": 1, "kept": 1, "body_chars": units[0].char_len}

    # Coarsen only if an extraordinarily huge page has > 120 paragraph units (merge consecutive tiny same-container units)
    work_segments: list[dict[str, Any]] = []
    if len(units) <= 105:
        for u in units:
            work_segments.append({
                "sid": len(work_segments),
                "units": [u],
                "ckey": u.container_key,
                "chars": u.char_len,
                "noisy": u.in_noise_ancestor,
                "ld": u.link_density,
            })
    else:
        for u in units:
            if (
                work_segments
                and work_segments[-1]["ckey"] == u.container_key
                and work_segments[-1]["noisy"] == u.in_noise_ancestor
                and len(work_segments[-1]["units"]) < 4
                and work_segments[-1]["chars"] + u.char_len < 420
            ):
                ws = work_segments[-1]
                ws["units"].append(u)
                ws["chars"] += u.char_len
                ws["ld"] = sum(x.link_density for x in ws["units"]) / len(ws["units"])
            else:
                work_segments.append({
                    "sid": len(work_segments),
                    "units": [u],
                    "ckey": u.container_key,
                    "chars": u.char_len,
                    "noisy": u.in_noise_ancestor,
                    "ld": u.link_density,
                })
        if len(work_segments) > 120:
            # Trim obvious leading/trailing pure nav crumbs if >120 segments remain
            work_segments = [
                ws for ws in work_segments
                if not (ws["noisy"] and ws["ld"] >= 0.65 and ws["chars"] < 80)
            ][:120]
            for idx_s, ws in enumerate(work_segments):
                ws["sid"] = idx_s

    if not work_segments:
        return units[0].text, {"units": len(units), "kept": 1}

    # Build ONE byte-identical reading-order outline shared across p_start, p_end, and interior surgery!
    per_seg_budget = max(55, min(140, 11500 // max(1, len(work_segments))))
    outline_lines = [
        f"URL: {url}",
        f"Title: {page_title[:200]}",
        f"Webpage Paragraphs in Reading Order (0..{len(work_segments)-1}):",
    ]
    seg_option_labels: list[str] = []
    for ws in work_segments:
        sid = ws["sid"]
        u0 = ws["units"][0]
        ulast = ws["units"][-1]
        ntag = " NOISE" if ws["noisy"] else ""
        txt_joined = " ".join(x.text for x in ws["units"])
        snip = txt_joined[:per_seg_budget]
        if len(txt_joined) > per_seg_budget:
            snip = txt_joined[: int(per_seg_budget * 0.68)] + " … " + ulast.text[-int(per_seg_budget * 0.28) :]
        line = f"[P{sid}] (<{u0.tag}> {ws['chars']}ch ld={ws['ld']:.2f}{ntag} {ws['ckey'][:28]}): {snip}"
        outline_lines.append(line)
        opt_snip = txt_joined[:115] + ("…" if len(txt_joined) > 115 else "")
        seg_option_labels.append(f"[P{sid}] (<{u0.tag}> {ws['chars']}ch ld={ws['ld']:.2f}{ntag}) {opt_snip}".replace("\n", " "))

    shared_state = "\n".join(outline_lines)[:15000]

    # Step 1: Parallel 16-option (`A..P`) tournaments for `p_start` and `p_end`!
    q_start = (
        "Which paragraph [Pi] is the FIRST paragraph (opening lead, dateline, or opening subheading) "
        "of the MAIN ARTICLE BODY TEXT? Skip top navigation menus, breadcrumbs, site headers, "
        "standalone article title/byline/publish-date lines, and social share bars."
    )
    q_end = (
        "Which paragraph [Pj] is the LAST paragraph (concluding sentence) of the MAIN ARTICLE BODY TEXT? "
        "Stop BEFORE author bios, article tag lists, copyright/reprint notices, newsletter signups, "
        "'Read More / Related Stories' lists, and user comments."
    )

    # Warm prefix cache on first call if multi-bucket, then run p_end concurrently
    r_start, r_end = await asyncio.gather(
        decide_tournament_16(
            client,
            page_key,
            state=shared_state,
            question=q_start,
            substantive_options=seg_option_labels,
            absent_option=None,
            warm_prefix_first=True,
        ),
        decide_tournament_16(
            client,
            page_key,
            state=shared_state,
            question=q_end,
            substantive_options=seg_option_labels,
            absent_option=None,
        ),
    )

    s_idx = int(r_start["cand_index"] or 0)
    e_idx = int(r_end["cand_index"] if r_end["cand_index"] is not None else len(work_segments) - 1)

    # If model accidentally reversed or collapsed end < start, recover around dense prose anchor
    if e_idx < s_idx:
        # Check top runner-ups of r_end that are >= s_idx
        valid_ends = [ri for ri, rp in r_end["runners"] if ri >= s_idx and rp >= 0.08]
        if valid_ends:
            e_idx = valid_ends[0]
        else:
            s_idx, e_idx = min(s_idx, e_idx), max(s_idx, e_idx)

    # Dominant Main-Article Container Continuity Safeguard:
    # Never prematurely truncate halfway through the same clean dominant `<article>` / `<div class="article-body">`
    # prose container when all segments inside that container have low link density and zero promo markers!
    clean_chars_by_ckey: dict[str, int] = {}
    clean_sids_by_ckey: dict[str, list[int]] = {}
    total_clean_prose = 0
    for ws in work_segments:
        ws_txt = " ".join(x.text for x in ws["units"])
        if (
            ws["ckey"] != "body"
            and not ws["noisy"]
            and ws["ld"] < 0.28
            and ws["chars"] >= 45
            and not _INTERIOR_PROMO_RE.search(ws_txt)
        ):
            clean_chars_by_ckey[ws["ckey"]] = clean_chars_by_ckey.get(ws["ckey"], 0) + ws["chars"]
            clean_sids_by_ckey.setdefault(ws["ckey"], []).append(ws["sid"])
            total_clean_prose += ws["chars"]

    if clean_chars_by_ckey and total_clean_prose >= 350:
        dom_ckey, dom_chars = max(clean_chars_by_ckey.items(), key=lambda kv: kv[1])
        dom_sids = clean_sids_by_ckey[dom_ckey]
        selected_Touches_dom = any(work_segments[i]["ckey"] == dom_ckey for i in range(s_idx, e_idx + 1))
        if len(dom_sids) >= 2 and (selected_Touches_dom or dom_chars >= 0.50 * total_clean_prose) and dom_chars >= 0.38 * total_clean_prose:
            # Expand strictly through contiguous/dense core of dom_ckey (ignoring isolated far-flung stragglers >6 segments away)
            core_sids = [dom_sids[0]]
            for sid_next in dom_sids[1:]:
                if sid_next - core_sids[-1] <= 6:
                    core_sids.append(sid_next)
                elif len(core_sids) <= 2:
                    core_sids = [sid_next]
                else:
                    break
            if len(core_sids) >= 2:
                s_idx = min(s_idx, core_sids[0])
                e_idx = max(e_idx, core_sids[-1])

    span_segments = work_segments[s_idx : e_idx + 1]
    span_units: list[ParaUnit] = [u for ws in span_segments for u in ws["units"]]

    # Step 2: Surgical interior noise removal ONLY on suspect interrupted units (ads, promos, high link density)
    suspect_indices: list[int] = []
    n_span = len(span_units)
    for idx, u in enumerate(span_units):
        is_promo = bool(_INTERIOR_PROMO_RE.search(u.text))
        is_high_link = u.link_density >= 0.42 and (u.char_len < 160 or u.in_noise_ancestor)
        is_noisy_box = u.in_noise_ancestor and (u.link_density >= 0.20 or u.char_len < 140)
        is_edge_meta = (idx == 0 or idx == n_span - 1) and (u.char_len < 42 or u.tag in ("figcaption", "li")) and n_span >= 3
        if is_promo or is_high_link or is_noisy_box or is_edge_meta:
            suspect_indices.append(idx)

    suspect_indices = suspect_indices[:20]
    drop_set: set[int] = set()

    if suspect_indices and n_span > 1:
        async def verify_suspect(idx: int) -> tuple[int, bool]:
            u = span_units[idx]
            pos_tag = "OPENING" if idx == 0 else ("CLOSING" if idx == n_span - 1 else "INTERIOR")
            q = (
                f"Paragraph ({pos_tag} #{idx+1}/{n_span}, <{u.tag}>, link_ratio={u.link_density:.2f}, container={u.container_key[:40]}):\n"
                f"{u.text[:600]}\n\n"
                "Is this genuine MAIN ARTICLE BODY TEXT (YES), or is it an interrupted ad, 'Read More / Related' promo, "
                "byline/timestamp/tag metadata, image credit/caption boilerplate, copyright notice, or share widget (NO)?"
            )
            res = await client.decide(page_key, kind="noul", state=shared_state, question=q)
            is_edge = idx == 0 or idx == n_span - 1
            keep_thr = threshold if is_edge else min(threshold, 0.34)
            keep = float(res["probabilities"][1]) >= keep_thr
            return idx, keep

        vres = await asyncio.gather(*(verify_suspect(i) for i in suspect_indices))
        for i, keep in vres:
            if not keep:
                drop_set.add(i)

    final_units = [u for idx, u in enumerate(span_units) if idx not in drop_set]
    if not final_units:
        final_units = span_units

    body_text = "\n\n".join(u.text for u in final_units)
    return body_text, {
        "total_units": len(units),
        "segments": len(work_segments),
        "p_start": s_idx,
        "p_end": e_idx,
        "span_units": n_span,
        "suspect_checked": len(suspect_indices),
        "dropped_noise": len(drop_set),
        "kept_paras": len(final_units),
        "body_chars": len(body_text),
    }
