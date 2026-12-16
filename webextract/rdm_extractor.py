"""RDM Recursive Web Extract Engine & Full-Page System 2 Baseline.

Implements:
  1. `extract_s2_fullpage`: Unmodified System 2 (Qwen3.8-27B, enable_thinking=False) reading full page text.
  2. `extract_rdm_hybrid`:
       - Level 1 (RDM Container/Block Selection): System 1 `choice` focuses on primary blocks/tables/card lists.
       - Level 2 (Shared-Prefix Typed Field Decisions):
           * Closed enum -> 1 System 1 `choice` with "use when" descriptions
           * Scalar numeric / SKU / string / URL -> 1 System 1 `choice` over [ABSENT] + multi-channel candidates
           * Multi-value primitive array (SWDE, etc.) -> 1 System 1 `choice` over [ABSENT] + Structural Groups + DOM nodes
             + selective runner-up `noul` verification for multi-value completeness
       - Level 3 (Deterministic Extraction + Short-Block System 2 Hybrid):
           * 100% deterministic verbatim copy / numeric parsing for SWDE & Zyte (0 System 2 calls!)
           * For LexBench-Web-Extract `array_of_objects`, nested objects, or `span-in-block` queries,
             System 1 locks onto the target table/block (~100-600 tokens) and delegates exact JSON span
             formatting to same-backbone System 2 (enable_thinking=False).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from webextract.client import DualSystemClient
from webextract.micro_span_s1 import decide_tournament_16, refine_span_s1
from webextract.set_decoder import gfm_decode_set
from webextract.parser import (
    AttrCandidate,
    MetaCandidate,
    ParsedPage,
    SemanticBlock,
    StructuralGroup,
    TextCandidate,
    norm_ws,
    parse_html,
    parse_price_number,
)

ABSENT_OPTION = "NONE / ABSENT — use when the main entity has no explicit value for this field on the page"

SKU_FIELD_RE = re.compile(
    r"(sku|product.?id|item.?id|offer.?id|asin|gtin|ean|upc|isbn|mpn|part.?num|catalog.?num|model.?num|"
    r"product.?code|item.?code|article.?code|article.?num|retailer.?item)",
    re.I,
)
SKU_KEY_RE = re.compile(
    r"(sku|product.?id|item.?id|offer.?id|asin|gtin|ean|upc|isbn|mpn|part.?num|catalog|prodid|code|evento|adno"
    r"|\bref\.?\b|\bart\.?\b|article|артикул|код|réf|referencia|codice|modelo|nummer|编号|货号|item\s*#|item\s*no|product\s*no|n[°º]\.?|№)",
    re.I,
)
PRICE_KEY_RE = re.compile(r"(price|amount|cost|offer|sale|currency)", re.I)
STOCK_KEY_RE = re.compile(
    r"(avail|stock|sold.?out|unavail|out.?of.?stock|in.?stock|add.?to.?cart|add.?to.?bag|add.?to.?basket|buy.?now|"
    r"preorder|backorder|notify.?me|agotado|нет в наличии|ausverkauft|rupture|esaurito|esgotado|temporarily|currently|"
    r"warenkorb|auf lager|ajouter au panier|en stock|añadir|adicionar|comprar|carrello|disponib|корзин|купить|в наличии|"
    r"koszyk|sepete|kurv|ostoskori|有货|无货|缺货|购物车|在庫|カート)",
    re.I,
)
URL_FIELD_RE = re.compile(
    r"(?:^|(?<=[^a-zA-Z0-9]))(url|urls|uri|uris|link|links|hyperlink|hyperlinks|href|src|"
    r"image|images|img|photo|photos|poster|posters|thumb|thumbnail|thumbnails|avatar|avatars|"
    r"logo|logos|badge|badges|banner|banners|fanart|icon|icons|website|websites|homepage|"
    r"webpage|pdf|youtube)(?:$|(?=[^a-zA-Z0-9]))",
    re.I,
)
IMAGE_FIELD_RE = re.compile(
    r"(?:^|(?<=[^a-zA-Z0-9]))(image|images|img|photo|photos|poster|posters|thumb|thumbnail|thumbnails|"
    r"avatar|avatars|logo|logos|badge|badges|banner|banners|fanart|icon|icons|picture|pictures)(?:$|(?=[^a-zA-Z0-9]))",
    re.I,
)
_HREF_LINK_RE = re.compile(
    r"(?:^|(?<=[^a-zA-Z0-9]))(link|links|hyperlink|hyperlinks|url|urls|uri|uris|href|website|websites|homepage|webpage|pdf|youtube)(?:$|(?=[^a-zA-Z0-9]))",
    re.I,
)
_GENERIC_PLACEHOLDER_FN = {
    "value", "values", "result", "results", "answer", "answers", "output", "outputs",
    "item", "items", "target", "targets", "field", "data",
}
LONG_TEXT_FIELD_RE = re.compile(r"(synopsis|summary|description|abstract|plot|overview|bio|biography|review|body|content|text|comment|note)", re.I)


def _camel_split(name: str) -> str:
    """Split camelCase/PascalCase identifiers (`getAdmissionUrl` -> `get Admission Url`) for clean regex token matching."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)


def _is_url_property(fname: str, fdesc: str, fschema: dict[str, Any], num_schema_props: int) -> bool:
    """Detect URL/href/src properties (including camelCase like `getAdmissionUrl` / `imageUrl` / `urlx`)."""
    if fschema.get("format") in ("uri", "url"):
        return True
    items_s = fschema.get("items")
    if isinstance(items_s, dict) and items_s.get("format") in ("uri", "url"):
        return True
    fn_split = _camel_split(fname)
    if URL_FIELD_RE.search(fn_split) or re.search(r"^(?:url|uri|href|link)[a-z0-9_]{0,3}$", fname.strip(), re.I):
        return True
    if num_schema_props <= 1 or fname.strip().lower() in _GENERIC_PLACEHOLDER_FN:
        return bool(URL_FIELD_RE.search(_camel_split(fdesc)))
    return False


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_json_lenient(text: str) -> Any:
    s = _strip_json_fences(text)
    try:
        return json.loads(s)
    except Exception:
        # Try extracting first top-level JSON object or array in order of appearance
        dec = json.JSONDecoder()
        for m in re.finditer(r"[\{\[]", s):
            try:
                obj, _ = dec.raw_decode(s, m.start())
                return obj
            except Exception:
                continue
        for pat in (r"\[.*\]", r"\{.*\}"):
            m = re.search(pat, s, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    pass
    return None


def _coerce_parsed_by_schema(parsed: Any, schema: dict[str, Any]) -> Any:
    """Preserve valid root list/object/primitive according to JSON Schema root type."""
    root_t = _primary_type(schema)
    if root_t == "array":
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and len(parsed) == 1:
            only_v = next(iter(parsed.values()))
            if isinstance(only_v, list):
                return only_v
        return []
    if isinstance(parsed, dict):
        return parsed
    return {}


def _clip_context_for_s2(
    context: str,
    schema: dict[str, Any],
    query: str,
    *,
    hard_char_cap: int = 42000,
    max_model_tokens: int = 32768,
    max_out_tokens: int = 3072,
) -> str:
    """Adaptively budget S2 context characters so CJK/symbol-dense HTML never exceeds max_model_len."""
    schema_s = json.dumps(schema, ensure_ascii=False)
    # Estimate conservative chars-per-token based on non-ASCII density (CJK ~1.2 chars/tok, ASCII ~3.0 chars/tok)
    sample = context[:8000]
    non_ascii_ratio = (sum(1 for ch in sample if ord(ch) > 127) / len(sample)) if sample else 0.0
    chars_per_tok = max(1.3, 2.8 - 1.5 * non_ascii_ratio)
    overhead_chars = len(schema_s) + len(query or "") + 1400
    avail_tokens = max(2048, max_model_tokens - max_out_tokens - 1024)
    char_budget = min(hard_char_cap, max(4000, int(avail_tokens * chars_per_tok) - overhead_chars))
    if len(context) <= char_budget:
        return context
    return context[:char_budget] + "\n...[truncated to fit context window]"


def _is_nullable(prop_schema: dict[str, Any]) -> bool:
    t = prop_schema.get("type")
    if isinstance(t, list) and "null" in t:
        return True
    if "enum" in prop_schema and None in prop_schema["enum"]:
        return True
    for comb in ("anyOf", "oneOf"):
        if any(sub.get("type") == "null" for sub in prop_schema.get(comb, [])):
            return True
    return False


def _primary_type(prop_schema: dict[str, Any]) -> str:
    t = prop_schema.get("type")
    if isinstance(t, str):
        return t
    if isinstance(t, list):
        for x in t:
            if x != "null":
                return x
    if "properties" in prop_schema:
        return "object"
    if "items" in prop_schema:
        return "array"
    return "string"


def _deref_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Dereference local JSON Schema $ref ($defs/definitions) and simplify nullable anyOf/oneOf unions."""
    if not isinstance(schema, dict):
        return schema
    defs = schema.get("$defs") or schema.get("definitions") or {}

    def _res(node: Any, depth: int = 0) -> Any:
        if depth > 14:
            return node
        if isinstance(node, list):
            return [_res(x, depth + 1) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref = str(node["$ref"])
            if ref.startswith("#/$defs/") or ref.startswith("#/definitions/"):
                ref_key = ref.split("/")[-1]
                target = dict(defs.get(ref_key, {}))
                for sk in ("description", "title", "default"):
                    if sk in node and sk not in target:
                        target[sk] = node[sk]
                return _res(target, depth + 1)
        out = {k: _res(v, depth + 1) for k, v in node.items() if k not in ("$defs", "definitions")}
        for comb in ("anyOf", "oneOf"):
            if comb in out and isinstance(out[comb], list):
                arms = out[comb]
                null_arms = [a for a in arms if isinstance(a, dict) and a.get("type") == "null"]
                non_null = [a for a in arms if not (isinstance(a, dict) and a.get("type") == "null")]
                if null_arms and len(non_null) == 1 and isinstance(non_null[0], dict):
                    merged = dict(non_null[0])
                    for sk in ("description", "title", "default"):
                        if sk in out and sk not in merged:
                            merged[sk] = out[sk]
                    t = merged.get("type")
                    if isinstance(t, str):
                        merged["type"] = [t, "null"]
                    elif isinstance(t, list) and "null" not in t:
                        merged["type"] = [*t, "null"]
                    return merged
        return out

    return _res(schema)


def _schema_is_complex(schema: dict[str, Any]) -> bool:
    """Detect array root, array_of_objects, or nested objects after dereferencing $defs/anyOf/oneOf."""
    deref = _deref_json_schema(schema)
    if _primary_type(deref) == "array":
        return True
    props = deref.get("properties", {})
    if not props and any(k in deref for k in ("anyOf", "oneOf", "allOf")):
        return True
    for sub in props.values():
        if not isinstance(sub, dict):
            continue
        pt = _primary_type(sub)
        if pt == "object":
            return True
        if pt == "array":
            items = sub.get("items", {})
            if isinstance(items, dict) and _primary_type(items) in ("object", "array"):
                return True
    return False


# ---------------------------------------------------------------------------
# Compact Page State Builders (Byte-identical prefix across fields!)
# ---------------------------------------------------------------------------


def _format_meta_summary(page: ParsedPage, max_items: int = 40) -> str:
    if not page.meta_nodes:
        return ""
    # Prioritize JSON-LD > microdata > meta > url > form > script
    prio = {"jsonld": 0, "microdata": 1, "meta": 2, "url": 3, "form": 4, "script": 5}
    ordered = sorted(page.meta_nodes, key=lambda m: (prio.get(m.source, 9), int(m.mid[1:])))
    lines = ["[Structured Metadata / JSON-LD / Script / URL]"]
    for m in ordered[:max_items]:
        ctx = f" ({m.context[:50]})" if m.context else ""
        lines.append(f"- [{m.source}:{m.key}] {m.value[:140]}{ctx}")
    return "\n".join(lines)


def _format_block_state(
    page: ParsedPage,
    selected_bids: list[str],
    max_chars: int = 12000,
    include_attrs: bool = False,
) -> str:
    bmap = {b.bid: b for b in page.blocks}
    parts = [f"URL: {page.url}", f"Title: {page.title}"]
    if page.canonical_url and page.canonical_url != page.url:
        parts.append(f"Canonical URL: {page.canonical_url}")
    meta_s = _format_meta_summary(page, max_items=35)
    if meta_s:
        parts.append(meta_s)
    parts.append("\n[Selected Page Content]")
    used = sum(len(p) for p in parts)
    sel_set = set(selected_bids)
    tables_by_bid: dict[str, list[dict[str, Any]]] = {}
    for tbl in page.tables:
        tables_by_bid.setdefault(tbl["block_id"], []).append(tbl)

    rendered_tids: set[str] = set()
    text_budget = max(2000, max_chars - 3500) if include_attrs else max_chars
    for bid in selected_bids:
        b = bmap.get(bid)
        if not b:
            continue
        noise = f" NOISE={','.join(b.noise_tags)}" if b.noise_tags else ""
        hd = f" heading={b.heading!r}" if b.heading else ""
        header = f"--- Block {b.bid} (<{b.tag}>{noise}{hd}) ---"
        # Preserve clean Markdown table structure for <table> blocks (crucial for table queries!)
        if b.is_table and bid in tables_by_bid:
            t_chunks = []
            for tbl in tables_by_bid[bid]:
                rendered_tids.add(tbl["tid"])
                lines_t = []
                if tbl["headers"]:
                    lines_t.append("| " + " | ".join(tbl["headers"]) + " |")
                    lines_t.append("| " + " | ".join("---" for _ in tbl["headers"]) + " |")
                for row in tbl["rows"][:120]:
                    lines_t.append("| " + " | ".join(row) + " |")
                t_chunks.append("\n".join(lines_t))
            chunk = "\n\n".join(t_chunks)
        else:
            chunk = b.text
        rem = text_budget - used - len(header) - 4
        if rem <= 100:
            break
        if len(chunk) > rem:
            chunk = chunk[:rem] + "…"
        parts.append(f"{header}\n{chunk}")
        used += len(header) + len(chunk) + 2

    # If include_attrs (Web-Extract) and any parsed <table> sat nested inside a non-table selected block,
    # append clean Markdown tables so row/column boundaries are 100% preserved!
    if include_attrs and used < max_chars - 250:
        unrendered_tbls = [t for t in page.tables if t["block_id"] in sel_set and t["tid"] not in rendered_tids]
        if unrendered_tbls:
            t_lines = ["\n[Structured HTML Tables]"]
            for tbl in unrendered_tbls[:6]:
                hdr = "| " + " | ".join(tbl["headers"]) + " |" if tbl["headers"] else ""
                body_rows = ["| " + " | ".join(r) + " |" for r in tbl["rows"][:80]]
                t_block = f"Table {tbl['tid']}:\n" + (hdr + "\n" if hdr else "") + "\n".join(body_rows)
                if used + len(t_block) > max_chars - 200:
                    break
                t_lines.append(t_block)
                used += len(t_block) + 2
            if len(t_lines) > 1:
                parts.append("\n".join(t_lines))
    if include_attrs and used < max_chars - 200:
        keep_attrs = (
            "src", "href", "alt", "type", "poster", "datetime", "action", "data-src", "srcset",
            "width", "height", "preload", "controls", "autoplay", "loop", "muted",
            "method", "name", "placeholder", "aria-label", "title", "value", "rel", "target",
        )
        b_attrs = [a for a in page.attr_nodes if a.block_id in sel_set and a.attr in keep_attrs]
        if b_attrs:
            # Prioritize media/form/semantic tags (video/source/audio/img/form/input/textarea/button) ahead of bulk nav links
            prio_tags = {"video", "source", "audio", "img", "form", "input", "textarea", "button", "iframe", "time"}
            b_attrs.sort(key=lambda a: (0 if a.tag in prio_tags else (1 if a.tag != "a" else 2)))
            attr_lines = ["\n[Selected HTML Attributes (raw & resolved)]"]
            for a in b_attrs[:120]:
                res_s = f" resolved={a.resolved_url}" if (a.resolved_url and a.resolved_url != a.value) else ""
                ctx_s = f" | {a.context[:70]}" if a.context else ""
                line = f"- <{a.tag} {a.attr}={a.value!r}{res_s}>{ctx_s}"
                if used + len(line) > max_chars:
                    break
                attr_lines.append(line)
                used += len(line) + 1
            if len(attr_lines) > 1:
                parts.append("\n".join(attr_lines))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Baseline 1: System 2 Full-Page Direct Extraction (Qwen3.8-27B, no thinking)
# ---------------------------------------------------------------------------


async def extract_s2_fullpage(
    client: DualSystemClient,
    page_key: str,
    raw_html: str,
    url: str,
    schema: dict[str, Any],
    query: str = "",
    max_chars: int = 24000,
    max_tokens: int = 1536,
    *,
    include_attrs: bool = False,
) -> dict[str, Any]:
    page = await asyncio.to_thread(parse_html, raw_html, url)
    # Build clean full-page representation (non-cookie blocks first + metadata; include_attrs=True for equal-evidence control)
    non_cookie = [b.bid for b in page.blocks if "cookie" not in b.noise_tags]
    if not non_cookie:
        non_cookie = [b.bid for b in page.blocks]
    state = _clip_context_for_s2(
        _format_block_state(page, non_cookie, max_chars=max_chars, include_attrs=include_attrs),
        schema,
        query,
        hard_char_cap=max_chars,
        max_out_tokens=max_tokens,
    )
    sys_prompt = (
        "You are a precise structured web data extractor. "
        "Extract ONLY facts explicitly supported by the page content or structured metadata. "
        "Return valid JSON matching the JSON Schema. "
        "Copy strings verbatim from the page without abbreviating. Return null or [] if a field is absent."
    )
    user_prompt = (
        (f"Task instruction:\n{query}\n\n" if query else "")
        + f"JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
        + f"Webpage:\n{state}\n\nReturn ONLY valid JSON:"
    )
    content, _ = await client.generate_s2(
        page_key,
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        json_schema=schema,
        max_tokens=max_tokens,
        temperature=0.0,
        enable_thinking=False,
    )
    parsed = _parse_json_lenient(content)
    return _coerce_parsed_by_schema(parsed, schema)


# ---------------------------------------------------------------------------
# Level 1 RDM: Recursive Semantic Block Selection
# ---------------------------------------------------------------------------


_QUERY_STOPS = frozenset({
    "the", "and", "for", "from", "with", "that", "this", "are", "was", "were", "have", "has", "had",
    "not", "but", "all", "any", "can", "into", "out", "about", "what", "which", "who", "when", "where",
    "how", "extract", "return", "list", "page", "section", "document", "text", "value", "values",
    "field", "fields", "exact", "only", "matching", "shown", "listed", "given", "include", "including",
    "exact", "verbatim", "string", "array", "object", "json", "schema", "using", "each", "their", "its",
})


def _query_terms(text: str) -> list[str]:
    toks = re.findall(r"[A-Za-z0-9_.\-]{3,}|[\u4e00-\u9fff]{2,}", text.lower())
    seen: set[str] = set()
    out: list[str] = []
    for t in toks:
        t_clean = t.strip("._-")
        if len(t_clean) >= 2 and t_clean not in _QUERY_STOPS and t_clean not in seen:
            seen.add(t_clean)
            out.append(t_clean)
    return out


def _snippet_for_query(text: str, terms: list[str], width: int = 200) -> str:
    flat = text.replace("\n", " ")
    if not terms or len(flat) <= width:
        return flat[:width]
    low = flat.lower()
    best_pos = -1
    for t in terms:
        pos = low.find(t)
        if pos >= 0:
            best_pos = pos
            break
    if best_pos < 0 or best_pos < width // 2:
        return flat[:width]
    s = max(0, best_pos - 45)
    return ("…" if s > 0 else "") + flat[s : s + width]


async def _rdm_select_blocks_query(
    client: DualSystemClient,
    page_key: str,
    page: ParsedPage,
    task_desc: str,
    max_chars: int = 38000,
) -> list[str]:
    """Query-aware RDM block selection for huge (>38K chars or >48 blocks) pages.

    Pre-scores ALL blocks across the entire document (zero blind truncation at block 40!),
    runs 1 System 1 `choice` over the top-40 query-centered candidates, and returns the
    RDM-selected blocks + top lexical matches + immediate neighbors in document order.
    """
    non_cookie = [b for b in page.blocks if "cookie" not in b.noise_tags]
    cands_all = non_cookie if non_cookie else list(page.blocks)
    if sum(b.char_len for b in cands_all) <= max_chars:
        return [b.bid for b in cands_all]

    terms = _query_terms(task_desc)
    attrs_by_bid: dict[str, str] = {}
    for a in page.attr_nodes:
        attrs_by_bid[a.block_id] = (attrs_by_bid.get(a.block_id, "") + f" {a.tag} {a.attr} {a.value} {a.context}")[:600]

    # Score every block across the full page (handles 600+ block 100K-char docs effortlessly!)
    scored: list[tuple[float, int]] = []
    for i, b in enumerate(cands_all):
        hay = (b.heading + " " + b.text + " " + attrs_by_bid.get(b.bid, "")).lower()
        h_low = b.heading.lower()
        sc = 0.0
        for t in terms:
            if t in hay:
                # Longer/rarer tokens and heading matches weigh higher
                w = min(3.0, 0.5 + len(t) / 4.0)
                sc += w * (2.5 if t in h_low else 1.0)
        if "nav" in b.noise_tags or "footer" in b.noise_tags:
            sc *= 0.35
        scored.append((sc, i))

    scored.sort(key=lambda x: (-x[0], x[1]))
    # Keep top-36 query-relevant blocks + first 4 intro blocks -> preserve document order
    top_idxs = sorted(set([i for _, i in scored[:36]] + list(range(min(4, len(cands_all))))))
    shortlist = [cands_all[i] for i in top_idxs]

    options = []
    for b in shortlist:
        nt = f" [{','.join(b.noise_tags)}]" if b.noise_tags else ""
        hd = f" H:{b.heading[:60]}" if b.heading else ""
        prev = _snippet_for_query(b.text, terms, width=180)
        options.append(f"{b.bid} <{b.tag}>{nt}{hd} | {prev}")

    chosen_orig: set[int] = set()
    if len(options) >= 2:
        state = f"URL: {page.url}\nTitle: {page.title}\nTotal blocks: {len(page.blocks)}"
        q = (
            f"Which page block contains the exact section needed to answer: {task_desc}? "
            "Prefer the section containing the specific facts/tables/code/attributes requested."
        )
        t_res = await decide_tournament_16(
            client,
            page_key,
            state=state,
            question=q,
            substantive_options=options,
            absent_option=None,
        )
        win_j = t_res["cand_index"]
        ranked = ([win_j] if win_j is not None else []) + [ri for ri, _ in t_res["runners"]]
        for j in ranked[:10]:
            oi = top_idxs[j]
            chosen_orig.add(oi)
            if oi - 1 >= 0:
                chosen_orig.add(oi - 1)
            if oi + 1 < len(cands_all):
                chosen_orig.add(oi + 1)

    # Greedily add highest-relevance blocks (and their immediate neighbors) up to max_chars budget
    used_chars = sum(cands_all[i].char_len for i in chosen_orig)
    for sc, oi in scored:
        if sc <= 0 and len(chosen_orig) >= 8:
            break
        if oi in chosen_orig:
            continue
        if used_chars + cands_all[oi].char_len > max_chars:
            continue
        chosen_orig.add(oi)
        used_chars += cands_all[oi].char_len
        for nb in (oi - 1, oi + 1):
            if 0 <= nb < len(cands_all) and nb not in chosen_orig and used_chars + cands_all[nb].char_len <= max_chars:
                chosen_orig.add(nb)
                used_chars += cands_all[nb].char_len

    return [cands_all[i].bid for i in sorted(chosen_orig)]


async def _rdm_select_blocks(
    client: DualSystemClient,
    page_key: str,
    page: ParsedPage,
    task_desc: str,
    max_selected: int = 6,
    schema_field_terms: set[str] | None = None,
) -> list[str]:
    """Use 1 System 1 `choice` (beam over probabilities) + schema-heading union to isolate content blocks."""
    # Filter out pure empty blocks; keep non-cookie blocks unless everything is tagged
    non_cookie = [b for b in page.blocks if "cookie" not in b.noise_tags]
    cands = non_cookie if non_cookie else list(page.blocks)

    # Only skip Level 1 pruning when the page is already tiny (<=6 blocks and <=8000 chars)
    total_chars = sum(b.char_len for b in cands)
    if len(cands) <= 6 and total_chars <= 8000:
        return [b.bid for b in cands]

    f_terms = schema_field_terms or set()

    def _matches_requested_heading(b: SemanticBlock) -> bool:
        if not f_terms or not b.heading:
            return False
        if "cookie" in b.noise_tags or "nav" in b.noise_tags or "footer" in b.noise_tags:
            return False
        hl = b.heading.lower()
        return any(t in hl for t in f_terms)

    # Merge tiny adjacent blocks if >48 blocks to stay fast and crisp
    # Sort/score overview preserving document order; cap options at 48
    if len(cands) > 48:
        # Prefer blocks without nav/footer/related noise (or blocks explicitly matching requested schema headings)
        clean = [b for b in cands if (not b.noise_tags) or _matches_requested_heading(b)]
        noisy = [b for b in cands if b.noise_tags and not _matches_requested_heading(b)]
        cands = (clean[:40] + noisy[:8])[:48]

    options = []
    for b in cands:
        nt = f" [{','.join(b.noise_tags)}]" if b.noise_tags else ""
        hd = f" H:{b.heading[:60]}" if b.heading else ""
        prev = b.text[:160].replace("\n", " ")
        options.append(f"{b.bid} <{b.tag}>{nt}{hd} | {prev}")

    if len(options) < 2:
        return [b.bid for b in cands]

    wants_rel = any(t in f_terms for t in ("recommend", "recommendations", "related", "similar"))
    avoid_clause = (
        "avoid navigation, cookie banners, and footers."
        if wants_rel
        else "avoid navigation, cookie banners, recommendations, and footers."
    )
    state = f"URL: {page.url}\nTitle: {page.title}\nTotal blocks: {len(page.blocks)}"
    q = (
        f"Which page block contains the primary main content for this extraction task: {task_desc}? "
        f"Prefer the main product/article/entity block; {avoid_clause}"
    )
    res = await client.decide(page_key, kind="choice", state=state, question=q, options=options)
    probs = [float(x) for x in res["probabilities"]]
    pmax = max(probs) if probs else 0.0
    ranked = sorted(range(len(cands)), key=lambda i: -probs[i])
    selected_idx = [i for i in ranked if probs[i] >= max(0.03, 0.12 * pmax)][:max_selected]
    if len(selected_idx) < min(3, len(cands)):
        for ri in ranked:
            if ri not in selected_idx:
                selected_idx.append(ri)
            if len(selected_idx) >= min(3, len(cands)):
                break
    # Always preserve the primary heading/title block if it is clean & non-noise so entity name is never pruned!
    title_words = {w.lower() for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{3,}", page.title)}
    for idx_b, b in enumerate(cands[:12]):
        if b.heading and not b.noise_tags:
            if idx_b not in selected_idx and (
                not title_words or any(w in b.heading.lower() for w in title_words)
            ):
                selected_idx.append(idx_b)
                break
    # RDM 2.1 Schema-Aware Section Union: preserve up to 5 clean blocks whose section heading explicitly matches
    # a requested schema attribute (e.g., `Recommendations`, `Fun Facts`, `Related Lists`, `Technical Specs`)
    if f_terms:
        extra_added = 0
        used_c = sum(cands[i].char_len for i in selected_idx)
        for idx_b, b in enumerate(cands):
            if idx_b in selected_idx:
                continue
            if _matches_requested_heading(b) and used_c + b.char_len <= 14500:
                selected_idx.append(idx_b)
                used_c += b.char_len
                extra_added += 1
                if extra_added >= 5:
                    break
    # Preserve original document order
    selected_idx.sort()
    return [cands[i].bid for i in selected_idx]


# ---------------------------------------------------------------------------
# Candidate Builders for Level 2 Field Decisions
# ---------------------------------------------------------------------------


def _build_price_candidates(page: ParsedPage, selected_bids: set[str], max_opts: int = 40) -> list[tuple[str, str]]:
    """Return list of (option_label_for_model, normalized_decimal_str)."""
    # Prefer selected blocks first, then structured meta, then other non-noise blocks
    raw_entries: list[tuple[int, str, str]] = []  # (priority, label, dec_str)
    seen_sig: set[tuple[str, str]] = set()

    def add_cand(prio: int, raw: str, tag_desc: str) -> None:
        dec = parse_price_number(raw)
        if not dec:
            return
        # Sanity: skip 0 or absurdly large numbers like phone/SKU timestamps (>1e9)
        try:
            d = Decimal(dec)
            if d <= 0 or d > Decimal("100000000"):
                return
        except InvalidOperation:
            return
        sig = (dec, tag_desc[:25])
        if sig in seen_sig:
            return
        seen_sig.add(sig)
        lbl = f"{dec}  [{tag_desc}] raw: {raw[:90]}".replace("\n", " ")
        raw_entries.append((prio, lbl, dec))

    # 1. Structured metadata (JSON-LD / microdata / meta / script)
    for mn in page.meta_nodes:
        if PRICE_KEY_RE.search(mn.key) and re.search(r"\d", mn.value):
            p = 0 if mn.source in ("jsonld", "microdata", "meta") else 2
            add_cand(p, mn.value, f"{mn.source}:{mn.key}")

    # 2. DOM text nodes containing digits & currency or price context
    CURR_RE = re.compile(r"[£$€¥₹₽]|USD|EUR|GBP|RUB|CLP|PKR|CHF|kr|zł|руб|Rs\.?|R\$|\.\d{2}\b|,\d{2}\b", re.I)
    for tn in page.text_nodes:
        if not re.search(r"\d", tn.text) or len(tn.text) > 120:
            continue
        in_sel = tn.block_id in selected_bids
        has_curr = bool(CURR_RE.search(tn.text))
        has_price_lbl = bool(PRICE_KEY_RE.search(tn.label_ctx) or "price" in tn.struct_path.lower())
        if not (has_curr or has_price_lbl or (in_sel and re.search(r"\d+[.,]\d{2}", tn.text))):
            continue
        flags = []
        if "strike" in tn.flags:
            flags.append("STRIKETHROUGH/OLD")
        if "related" in tn.flags:
            flags.append("RELATED/RECOMMENDED")
        if "cookie" in tn.flags or "footer" in tn.flags:
            flags.append("NOISE")
        if tn.label_ctx:
            flags.append(tn.label_ctx[:50])
        tag_desc = f"DOM<{tn.tag}>" + (" " + " ".join(flags) if flags else "")
        prio = 1 if (in_sel and "related" not in tn.flags and "strike" not in tn.flags) else (3 if in_sel else 4)
        add_cand(prio, tn.text, tag_desc)
        if tn.element_text and tn.element_text != tn.text and len(tn.element_text) <= 100:
            add_cand(prio, tn.element_text, tag_desc + " (combined)")

    # Deduplicate keeping highest priority per distinct (dec, is_strike, is_related)
    raw_entries.sort(key=lambda x: x[0])
    out: list[tuple[str, str]] = []
    seen_dec_count: dict[str, int] = {}
    for _, lbl, dec in raw_entries:
        # Allow up to 2 distinct contexts per numeric value (e.g., JSON-LD + DOM) so model sees confirmation
        if seen_dec_count.get(dec, 0) >= 2:
            continue
        seen_dec_count[dec] = seen_dec_count.get(dec, 0) + 1
        out.append((lbl, dec))
        if len(out) >= max_opts:
            break
    return out


def _build_sku_candidates(page: ParsedPage, selected_bids: set[str], max_opts: int = 48) -> list[tuple[str, str]]:
    """Return list of (option_label_for_model, sku_str) across all 4 channels with strict SKU token hygiene."""
    entries: list[tuple[int, str, str]] = []
    seen_low: dict[str, int] = {}  # lowercase -> index in entries (allows uppercase DOM/JSON-LD to upgrade lowercase URL)
    NOISE_SKU_WORDS = {
        "true", "false", "null", "none", "instock", "outofstock", "usd", "eur", "gbp", "value", "undefined",
        "sel-msku-variation", "product", "item", "default", "standard", "unknown", "n/a",
    }

    def add(prio: int, val: str, desc: str) -> None:
        v = norm_ws(val).strip(".,;:()[]{}")
        if not v or len(v) < 2 or len(v) > 40:
            return
        # Reject prose phrases (3+ words), decimal prices (e.g. "21.99", "220.00"), and 15+ digit tracking tokens
        if v.count(" ") >= 2 or re.fullmatch(r"\d{15,}", v) or v.startswith(("http://", "https://")):
            return
        if re.fullmatch(r"\d{1,6}\.\d{2}", v) and not desc.startswith(("jsonld:", "meta:", "microdata:")):
            return
        # Real SKUs almost always contain a digit (unless explicit jsonld/meta/microdata sku)
        if not re.search(r"\d", v) and not desc.startswith(("jsonld:", "meta:", "microdata:")):
            return
        vl = v.lower()
        if vl in NOISE_SKU_WORDS or vl.endswith(("kg", "ml", "cm", "mm", "gb", "mb", "kn", "eur", "usd")):
            return
        if vl in seen_low:
            # Upgrade lowercase URL value if we later see uppercase canonical form from DOM/JSON-LD!
            prev_i = seen_low[vl]
            prev_p, _, prev_v = entries[prev_i]
            if prev_v.islower() and any(c.isupper() for c in v):
                entries[prev_i] = (min(prev_p, prio), f"{v}  [{desc}]".replace("\n", " "), v)
            return
        seen_low[vl] = len(entries)
        entries.append((prio, f"{v}  [{desc}]".replace("\n", " "), v))

    # 1. JSON-LD / Microdata / Meta SKU & ID keys (skip postalCode / address!)
    for mn in page.meta_nodes:
        kl = mn.key.lower()
        if "postal" in kl or "zip" in kl or "address" in kl:
            continue
        if mn.source in ("jsonld", "microdata", "meta") and SKU_KEY_RE.search(kl):
            add(0, mn.value, f"{mn.source}:{mn.key}")
    # 2. Canonical & page URL IDs (NEVER let noisy DOM tokens crowd out canonical URL product IDs!)
    for mn in page.meta_nodes:
        if mn.source == "url":
            if not re.search(r"\d", mn.value) or len(mn.value) > 32:
                continue
            p = 1 if mn.key.startswith("canonical") else 2
            add(p, mn.value, f"URL:{mn.key}")
    # 3. Form hidden inputs & buy-button/option URL IDs (high authority for ASIN / product_id!)
    for mn in page.meta_nodes:
        if mn.source == "form" and SKU_KEY_RE.search(mn.key):
            add(1, mn.value, f"form:{mn.key}" + (f" ({mn.context})" if mn.context else ""))
    # 4. HTML data-* attributes
    for an in page.attr_nodes:
        if SKU_KEY_RE.search(an.attr):
            add(2, an.value, f"attr:{an.attr} <{an.tag}>")
    # 5. Script KV pairs matching SKU/ID keys
    for mn in page.meta_nodes:
        if mn.source == "script" and SKU_KEY_RE.search(mn.key):
            add(2, mn.value, f"script:{mn.key} | {mn.context[:50]}")
    # 6. Visible DOM text nodes with multilingual SKU/Ref/Art/Code/EAN labels OR standalone NNNN/NNN codes
    CODE_TOK_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_./-]{2,32}\b")
    STANDALONE_CODE_RE = re.compile(r"\b\d{4}/\d{3,4}\b")
    for tn in page.text_nodes:
        if len(tn.text) > 140 or "cookie" in tn.flags or "footer" in tn.flags or "related" in tn.flags:
            continue
        in_sel_clean = tn.block_id in selected_bids
        has_sku_ctx = bool(SKU_KEY_RE.search(tn.label_ctx) or SKU_KEY_RE.search(tn.text))
        if has_sku_ctx:
            p = 2 if in_sel_clean else 4
            if len(tn.text) <= 36 and tn.text.count(" ") <= 1 and re.search(r"\d", tn.text):
                add(p, tn.text, f"DOM<{tn.tag}> {tn.label_ctx[:40]}")
            for m in CODE_TOK_RE.finditer(tn.text):
                tok = m.group(0).strip(".,;:()")
                if re.search(r"\d", tok) and len(tok) >= 3:
                    add(p + 1, tok, f"DOM_tok<{tn.tag}> {tn.text[:55]}")
        elif in_sel_clean:
            for m in STANDALONE_CODE_RE.finditer(tn.text):
                tok = m.group(0)
                if not re.fullmatch(r"(?:19|20)\d{2}/\d{2,4}", tok):
                    add(3, tok, f"DOM_tok<{tn.tag}> {tn.text[:55]}")

    entries.sort(key=lambda x: x[0])
    return [(lbl, val) for _, lbl, val in entries[:max_opts]]


def _format_group_preview(vals: list[str], max_items: int = 4, item_chars: int = 44) -> str:
    if len(vals) <= max_items:
        shown = [v[:item_chars] for v in vals]
        return "[" + ", ".join(repr(s) for s in shown) + "]"
    head = [v[:item_chars] for v in vals[:3]]
    tail = vals[-1][:item_chars]
    return "[" + ", ".join(repr(s) for s in head) + f", ..., {tail!r}]"


def _build_url_array_candidates(
    page: ParsedPage,
    selected_bids: set[str],
    field_name: str,
    field_desc: str,
    max_opts: int = 160,
    include_groups: bool = True,
) -> list[tuple[str, str, list[str], str]]:
    """Build Attribute Repeating Groups (AG) + single @href/@src/@data-src nodes (+ text URLs for website fields).

    Enables 1-pass 100%-recall extraction of 2..246-item link/image/PDF arrays (LiveWeb-IE, etc.)
    while preserving visible text domain URLs (e.g. SWDE university `website` = 'www.foo.edu').
    """
    out: list[tuple[str, str, list[str], str]] = []
    f_all = (field_name + " " + field_desc).lower()
    if IMAGE_FIELD_RE.search(field_name):
        want_img = True
    elif _HREF_LINK_RE.search(field_name):
        want_img = False
    else:
        want_img = bool(IMAGE_FIELD_RE.search(field_desc))
    want_text_site = any(tok in field_name.lower() for tok in ("website", "homepage", "domain", "site")) or (
        field_name.strip().lower() in _GENERIC_PLACEHOLDER_FN
        and any(tok in f_all for tok in ("website", "homepage", "domain"))
    )
    f_tokens = {t for t in re.split(r"[^a-z0-9]+", f_all) if len(t) >= 3 and t not in ("url", "link", "href", "src")}
    redirect_re = re.compile(r"(?:affiliatejump|desturl=|redirect|click\?|doubleclick|javascript:)", re.I)

    # 1. Attribute Structural Groups (AG0..AGk) — emit BOTH raw & full URL groups when relative URLs exist!
    block_noise_map = {b.bid: b.noise_tags for b in page.blocks}
    want_nav_explicitly = any(t in f_tokens for t in ("nav", "menu", "footer", "header", "breadcrumb"))
    if include_groups:
        ag_scored: list[tuple[int, int, str, list[str], str]] = []
        for ag in page.attr_groups:
            b_nt = block_noise_map.get(ag.block_id, ())
            sp_low = ag.struct_path.lower()
            is_noisy_grp = (
                "cookie" in b_nt
                or "footer" in b_nt
                or "nav" in b_nt
                or "/nav" in sp_low
                or "/footer" in sp_low
            )
            if ag.block_id not in selected_bids and is_noisy_grp and not want_nav_explicitly:
                continue
            ag_attr_base = ag.attr.split("@")[-1] if "@" in ag.attr else ag.attr
            is_img_attr = ag.tag == "img" or ag_attr_base in ("src", "data-src", "poster")
            is_href_attr = ag_attr_base == "href"
            sc = 0
            if want_img and is_img_attr:
                sc += 30
            elif (not want_img) and is_href_attr:
                sc += 30
            if ag.block_id in selected_bids:
                sc += 28
            elif is_noisy_grp:
                sc -= 25
            ctx_low = (" ".join(ag.sample_contexts) + " " + ag.struct_path + " " + ag.values[0]).lower()
            if any(tok in ctx_low for tok in f_tokens):
                sc += 15
            if 2 <= len(ag.values) <= 300:
                sc += 5
            fl_s = f" [{','.join(b_nt)}]" if b_nt else ""
            sp_tail = "/".join(ag.struct_path.strip("/").split("/")[-3:])
            path_s = f" path={sp_tail[:44]}" if sp_tail else ""
            ctx_s = f" | ctx={', '.join(repr(c[:32]) for c in ag.sample_contexts[:2])}" if ag.sample_contexts else ""
            prev = _format_group_preview(ag.values, max_items=3, item_chars=52)
            attr_disp = ag.attr if "@" in ag.attr else f"@{ag.attr}"
            lbl = f"ATTR_GROUP {ag.gid} ({len(ag.values)} items, <{ag.tag} {attr_disp}>{fl_s}{path_s}{ctx_s}): {prev}".replace("\n", " ")
            ag_scored.append((-sc, -len(ag.values), lbl, list(ag.values), ag.struct_path))

        ag_scored.sort(key=lambda x: (x[0], x[1]))
        for _, _, lbl, vals, sp in ag_scored[:64]:
            out.append((lbl, "attr_group", vals, sp))

    # 1b. When extracting a single entity's `website`/`homepage` (`want_text_site and not include_groups`),
    # prioritize clean visible text domain URLs (e.g. `www.husson.edu`) BEFORE redirect `@href` attributes!
    def _collect_visible_text_urls(limit_n: int) -> list[tuple[str, str, list[str], str]]:
        t_out: list[tuple[str, str, list[str], str]] = []
        seen_t: set[str] = set()
        ordered_tns = [tn for tn in page.text_nodes if tn.block_id in selected_bids] + [
            tn for tn in page.text_nodes if tn.block_id not in selected_bids
        ]
        for tn in ordered_tns:
            if len(t_out) >= limit_n:
                break
            if tn.is_split_sub or not tn.text or len(tn.text) > 160 or "footer" in tn.flags or "cookie" in tn.flags:
                continue
            if tn.text in seen_t:
                continue
            tl = tn.text.lower()
            cl = tn.label_ctx.lower()
            if (
                "www." in tl or ".edu" in tl or ".org" in tl or ".com" in tl or ".gov" in tl or ".net" in tl
                or "http" in tl or "website" in cl or "web" in cl
            ):
                seen_t.add(tn.text)
                ctx = f" | label={tn.label_ctx[:35]}" if tn.label_ctx else ""
                t_out.append((f"<{tn.tag}{ctx}> {tn.text[:140]}".replace("\n", " "), "node", [tn.text], tn.xpath))
        return t_out

    if want_text_site and not include_groups:
        out.extend(_collect_visible_text_urls(32))

    # 2. Individual Attribute Nodes (BOTH raw & resolved when relative!) for 1-item or runner-up links
    seen_u: set[str] = set()
    attr_scored: list[tuple[int, int, str, list[str], str]] = []
    for idx, an in enumerate(page.attr_nodes):
        if an.attr not in ("href", "src", "data-src", "poster", "action"):
            continue
        if "cookie" in an.flags or "footer" in an.flags:
            continue
        is_img_attr = an.tag == "img" or an.attr in ("src", "data-src", "poster")
        sc = 0
        if want_img and is_img_attr:
            sc += 25
        elif (not want_img) and an.attr == "href":
            sc += 25
        if an.block_id in selected_bids and "nav" not in an.flags:
            sc += 12
        if "nav" in an.flags:
            sc -= 15
        ctx_low = (an.context + " " + (an.value or "") + " " + (an.resolved_url or "")).lower()
        if any(tok in ctx_low for tok in f_tokens):
            sc += 15
        if want_text_site and redirect_re.search(ctx_low):
            sc -= 35
        ctx_s = f" | {an.context[:55]}" if an.context else ""
        # Emit raw value first, and resolved URL if different!
        for mode_lbl, val in (("raw", an.value), ("full", an.resolved_url)):
            if not val or val in seen_u:
                continue
            seen_u.add(val)
            lbl = f"<{an.tag} {mode_lbl} @{an.attr}>{ctx_s} {val[:110]}".replace("\n", " ")
            attr_scored.append((-sc, idx, lbl, [val], an.xpath))

    attr_scored.sort(key=lambda x: (x[0], x[1]))
    rem_a = max_opts - len(out) - (24 if (want_text_site and include_groups) else 0)
    for _, _, lbl, vals, xp in attr_scored[: max(16, rem_a)]:
        out.append((lbl, "node", vals, xp))

    # 3. For `website`/`homepage` fields when `include_groups=True`, also include visible text URL/domain nodes!
    if want_text_site and include_groups:
        out.extend(_collect_visible_text_urls(max(0, max_opts - len(out))))

    return out[:max_opts]


_KNOWN_SPEC_PREFIX_RE = re.compile(
    r"\b(age|dob|born|birth|died|height|weight|ht|wt|phone|tel|fax|email|web|website|url|price|msrp|sku|isbn|issn|"
    r"upc|ean|asin|model|mpn|date|published|updated|posted|released|release|author|by|writer|editor|runtime|"
    r"duration|length|rated|mpaa|rating|genre|director|producer|starring|cast|studio|distributor|language|country|"
    r"budget|gross|box\s*office|coach|team|college|school|high\s*school|draft|position|pos|experience|exp|salary|"
    r"career|number|jersey|hometown|nationality|zoom|resolution|sensor|battery|weight|dimensions|size|display|"
    r"screen|processor|cpu|ram|memory|storage|os|camera|engine|transmission|trans|drivetrain|mileage|mpg|fuel|"
    r"exterior|interior|color|vin|stock|location|address|city|state|tuition|enrollment|founded|type|president|"
    r"mascot|conference|endowment|acceptance|deadline|publisher|pages|format|edition|binding|hours|cuisine|"
    r"neighborhood|parking|dress|payment|company|department|category|job\s*id|req|experience|education|status)\b",
    re.I,
)


_STANDALONE_SPEC_COLON_RE = re.compile(
    r"^\s*(?:age|dob|born|birth\s*date|height|ht|weight|wt|gender|sex|bats|throws|position|pos|"
    r"college|school|draft|experience|exp|salary|number|no|status|mpaa|rated|runtime)\s*:\s*$",
    re.I,
)


def _build_swde_field_candidates(
    page: ParsedPage,
    selected_bids: set[str],
    field_name: str,
    field_desc: str,
    max_opts: int = 360,
    include_groups: bool = True,
    is_qa: bool = False,
) -> list[tuple[str, str, list[str], str]]:
    """Build repeating StructuralGroups + 2D-coordinate-enriched DOM text-node candidates.

    RDM 2.0 Upgrades:
      - Preserves distinct `(text, 2D table row/col/kv context)` cells so repeated numeric/boolean cells
        (e.g. '0', '24', 'Yes') across different table rows/columns are NEVER collapsed!
      - Rescues `is_split_sub` prefix-stripped values (e.g. `Age: 24` -> `24`) when no standalone atomic
        node exists and the prefix matches the target field or known metadata/spec labels (preventing
        false title splits like `Mission: Impossible`).
    """
    out: list[tuple[str, str, list[str], str]] = []
    seen_node_sigs: set[tuple[str, str]] = set()
    label_prefix_re = re.compile(r"^([A-Za-z][A-Za-z0-9 /.#()_\-]{1,32}|[\u4e00-\u9fff\uac00-\ud7af]{1,12})\s*[:：]\s+.+$")
    f_all = (field_name + " " + field_desc).lower()
    f_tokens = {t for t in re.split(r"[^a-z0-9\u4e00-\u9fff\uac00-\ud7af]+", f_all) if len(t) >= 2}
    _GENERIC_GRP_STOP = {
        "overview", "general", "information", "details", "domain", "movie", "university",
        "nbaplayer", "auto", "book", "camera", "job", "restaurant", "main", "page", "profile",
    }
    leaf_seg_low = field_name.split("|")[-1].split("&&&")[-1].lower()
    desc_leaf_low = field_desc.split(">")[-1].split(" - ")[-1].lower() if ("|" in field_name or "&&&" in field_name) else field_desc.lower()
    g_match_tokens = {
        t for t in re.split(r"[^a-z0-9\u4e00-\u9fff\uac00-\ud7af]+", leaf_seg_low)
        if len(t) >= 3 and t not in _GENERIC_GRP_STOP
    }
    is_title_like = bool(re.search(r"\b(title|headline|movie_title|book_title|article_title)\b", f_all)) and not is_qa
    is_singular_entity_name = field_name.strip().lower() in ("topic_entity_name", "entity_name", "main_entity_name")
    wants_heading_list = (
        not is_singular_entity_name
        and bool(
            re.search(
                r"\b(title|titles|name|names|headline|headlines|heading|headings|section|sections|topic|topics|"
                r"course|courses|program|programs|major|majors|item|items|article|articles|product|products|"
                r"event|events|show|shows|award|awards|paper|papers|game|games)\b",
                leaf_seg_low + " " + desc_leaf_low,
            )
        )
    )
    allow_split_sub = (
        is_qa
        or ("&&&" in field_name and not field_name.rstrip().endswith((":", "：")))
        or ("|" not in field_name and bool(_STANDALONE_SPEC_COLON_RE.match(field_name)))
    )
    want_long = bool(LONG_TEXT_FIELD_RE.search(f_all))

    # 0. Repeating Text StructuralGroups (G0..Gk, >=2 items) for multi-value list/array extraction!
    block_noise_map_g = {b.bid: b.noise_tags for b in page.blocks}
    want_nav_g = any(t in f_tokens for t in ("nav", "menu", "footer", "header", "breadcrumb"))
    if include_groups and page.groups and not is_singular_entity_name:
        g_scored: list[tuple[int, int, str, list[str], str]] = []
        for g in page.groups:
            if len(g.values) < 2:
                continue
            if g.tag in ("th", "dt", "label") and not want_nav_g:
                continue
            if g.tag in ("h1", "h2", "h3", "h4", "h5", "h6") and not wants_heading_list:
                continue
            b_nt = block_noise_map_g.get(g.block_id, ())
            sp_low = g.struct_path.lower()
            is_noisy_grp = (
                "cookie" in b_nt
                or "footer" in b_nt
                or "nav" in b_nt
                or "/nav" in sp_low
                or "/footer" in sp_low
            )
            if g.block_id not in selected_bids and is_noisy_grp and not want_nav_g:
                continue
            sc = 0
            if g.block_id in selected_bids:
                sc += 30
            elif is_noisy_grp:
                sc -= 25
            low_g = (g.label_ctx + " " + g.struct_path + " " + " ".join(g.values[:3])).lower()
            if any(tok in low_g for tok in g_match_tokens):
                sc += 20
            if 2 <= len(g.values) <= 250:
                sc += 6
            if g.tag in ("a", "li", "td", "span", "p", "dd") or (g.tag in ("h2", "h3", "h4") and wants_heading_list):
                sc += 4
            fl_s = f" [{','.join(b_nt)}]" if b_nt else ""
            sp_tail = "/".join(g.struct_path.strip("/").split("/")[-3:])
            path_s = f" path={sp_tail[:44]}" if sp_tail else ""
            ctx = f" | label={g.label_ctx[:48]}" if g.label_ctx else ""
            prev = _format_group_preview(g.values, max_items=4, item_chars=40)
            lbl = f"GROUP {g.gid} ({len(g.values)} items, <{g.tag or 'node'}>{fl_s}{path_s}{ctx}): {prev}".replace("\n", " ")
            g_scored.append((-sc, -len(g.values), lbl, list(g.values), g.struct_path))
        g_scored.sort(key=lambda x: (x[0], x[1]))
        max_groups = min(48, max(12, max_opts // 5))
        for _, _, lbl, vals, sp in g_scored[:max_groups]:
            out.append((lbl, "group", vals, sp))

    # 0b. Long meta description/synopsis candidate when field explicitly asks for synopsis/description/summary
    if want_long:
        for mn in page.meta_nodes:
            if mn.source == "meta" and any(k in mn.key.lower() for k in ("desc", "synopsis", "summary", "abstract")):
                if len(mn.value) >= 40 and (mn.value, "") not in seen_node_sigs:
                    seen_node_sigs.add((mn.value, ""))
                    snip = mn.value[:150] + (f"... ({len(mn.value)} chars)" if len(mn.value) > 150 else "")
                    out.append((f"<meta:{mn.key}> {snip}".replace("\n", " "), "node", [mn.value], f"/head/meta[@name={mn.key}]"))
                    break

    atomic_texts_lower: set[str] = {
        tn.text.lower() for tn in page.text_nodes if not tn.is_split_sub and "combined_elem" not in tn.flags
    }

    priority_items: list[tuple[int, int, str, str, list[str], str]] = []  # (-match_score, doc_idx, lbl, kind, vals, xp)
    by_block_items: dict[str, list[tuple[int, str, str, list[str], str]]] = {}
    fallback_items: list[tuple[int, int, str, str, list[str], str]] = []

    # Two-pass ordering: process `selected_bids` nodes FIRST so an unselected nav/breadcrumb duplicate earlier
    # in the DOM NEVER steals `seen_node_sigs` from a `<h1>` heading or spec value inside `selected_bids`!
    ordered_tns = [
        (doc_idx, tn) for doc_idx, tn in enumerate(page.text_nodes) if tn.block_id in selected_bids
    ] + [
        (doc_idx, tn) for doc_idx, tn in enumerate(page.text_nodes) if tn.block_id not in selected_bids
    ]

    for doc_idx, tn in ordered_tns:
        if tn.tag == "option":
            continue
        if not tn.text or len(tn.text) > 4000:
            continue
        if tn.is_split_sub:
            if is_title_like or tn.text.lower() in atomic_texts_lower:
                continue
            if not allow_split_sub:
                continue
        # Skip 1-char non-alphanumeric punctuation dividers ("|", "-", "•", "»", ":")
        if len(tn.text) == 1 and not tn.text.isalnum():
            continue
        # Skip pure colon-ending field labels (e.g. "Publisher:", "ISBN 13:")
        if tn.text.rstrip().endswith((":", "：")) and len(tn.text) <= 32:
            continue
        # Skip "Label: Value" combined wrappers when pure atomic "Value" already exists
        if "combined_elem" in tn.flags:
            m_lp = label_prefix_re.match(tn.text)
            if m_lp:
                val_part = tn.text.split(":", 1)[-1].split("：", 1)[-1].strip().lower()
                if val_part in atomic_texts_lower:
                    continue

        has_2d_ctx = ("cell" in tn.flags) or any(k in tn.label_ctx for k in ("row=", "col=", "kv=", "dt=", "prefix="))
        dedup_ctx = tn.label_ctx[:90] if has_2d_ctx else ""
        sig = (tn.text, dedup_ctx)
        if sig in seen_node_sigs:
            continue
        seen_node_sigs.add(sig)

        ctx = f" | label={tn.label_ctx[:80]}" if tn.label_ctx else ""
        vis_flags = [fl for fl in tn.flags if fl != "combined_elem"]
        fl = f" [{','.join(vis_flags)}]" if vis_flags else ""
        disp = tn.text[:140] + (f"… ({len(tn.text)}c)" if len(tn.text) > 140 else "")
        lbl = f"<{tn.tag}{fl}{ctx}> {disp}".replace("\n", " ")

        low_ctx = (tn.label_ctx + " " + tn.text[:80]).lower()
        hit_cnt = sum(1 for tok in f_tokens if tok in low_ctx)
        is_field_match = hit_cnt > 0
        is_heading = "heading" in tn.flags
        is_long_match = want_long and len(tn.text) >= 180

        if tn.block_id in selected_bids:
            if is_field_match or is_heading or is_long_match:
                m_sc = hit_cnt * 10 + (6 if is_heading else 0)
                priority_items.append((-m_sc, doc_idx, lbl, "node", [tn.text], tn.xpath))
            else:
                by_block_items.setdefault(tn.block_id, []).append((doc_idx, lbl, "node", [tn.text], tn.xpath))
        elif "cookie" not in tn.flags and "footer" not in tn.flags and "nav" not in tn.flags:
            sc = (12 if is_heading else 0) + (10 * hit_cnt) + (8 if is_long_match else 0) + 1
            fallback_items.append((sc, doc_idx, lbl, "node", [tn.text], tn.xpath))

    node_budget = max(16, max_opts - len(out))
    priority_items.sort(key=lambda x: (x[0], x[1]))
    chosen: list[tuple[int, str, str, list[str], str]] = [
        (d_idx, lbl, kind, vals, xp) for _, d_idx, lbl, kind, vals, xp in priority_items[:node_budget]
    ]
    # 2. Fair round-robin across ALL selected blocks so a giant table never starves other selected blocks!
    rem = node_budget - len(chosen)
    if rem > 0 and by_block_items:
        queues = [by_block_items[bid] for bid in by_block_items]
        pos = [0] * len(queues)
        while rem > 0:
            progressed = False
            for qi, q in enumerate(queues):
                if pos[qi] < len(q) and rem > 0:
                    chosen.append(q[pos[qi]])
                    pos[qi] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
    # 3. Restore clean original document order for selected-block items!
    chosen.sort(key=lambda x: x[0])
    out.extend((lbl, kind, vals, xp) for _, lbl, kind, vals, xp in chosen)

    # 4. Fill remaining budget with high-signal non-selected fallback nodes
    rem2 = max_opts - len(out)
    if rem2 > 0 and fallback_items:
        fallback_items.sort(key=lambda x: (-x[0], x[1]))
        for _, _, lbl, kind, vals, xp in fallback_items[:rem2]:
            out.append((lbl, kind, vals, xp))
    return out


# ---------------------------------------------------------------------------
# Main RDM Hybrid Extractor
# ---------------------------------------------------------------------------


def _format_tournament_candidates_trace(
    cands: list[tuple[str, Any]],
    tr: dict[str, Any],
    nullable: bool,
) -> list[dict[str, Any]]:
    """Build auditable slot-by-slot candidate provenance & calibrated probability trace."""
    items: list[dict[str, Any]] = []
    if nullable:
        items.append(
            {
                "slot": "A",
                "cand_index": None,
                "value": None,
                "label": ABSENT_OPTION,
                "prob": round(float(tr.get("none_prob", 0.0)), 6),
            }
        )
    slot_offset = 1 if nullable else 0
    cand_probs = tr.get("final_cand_probs")
    if cand_probs is None:
        cand_probs = []
        win_ci = tr.get("cand_index")
        if win_ci is not None:
            cand_probs.append((int(win_ci), float(tr.get("confidence", 0.0))))
        cand_probs.extend((int(ci), float(p)) for ci, p in (tr.get("runners") or []))
    for pos, (ci, prob) in enumerate(cand_probs):
        if 0 <= ci < len(cands):
            slot_idx = slot_offset + pos
            slot_lbl = chr(ord("A") + slot_idx) if slot_idx < 26 else f"S{slot_idx}"
            raw_lbl, raw_val = cands[ci]
            items.append(
                {
                    "slot": slot_lbl,
                    "cand_index": ci,
                    "value": raw_val,
                    "label": raw_lbl,
                    "prob": round(float(prob), 6),
                }
            )
    return items


async def extract_rdm_hybrid(
    client: DualSystemClient,
    page_key: str,
    raw_html: str,
    url: str,
    schema: dict[str, Any],
    query: str = "",
    *,
    allow_s2_span: bool = True,
    s1_thinking: str = "off",
    unlock_flat_span_gate: bool | None = None,
    span_gate_threshold: float = 0.15,
    s2_gate_mode: str = "auto",
    only_fields: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unified RDM Recursive Decision + Deterministic + Short-Block System 2 Hybrid Extractor."""
    import time as _time_mod

    page = await asyncio.to_thread(parse_html, raw_html, url)
    raw_schema = schema
    eff_schema = _deref_json_schema(schema)
    props = eff_schema.get("properties", {})
    unlock_eff = (
        (os.environ.get("WE_UNLOCK_SPAN_GATE", "1") == "1")
        if unlock_flat_span_gate is None
        else bool(unlock_flat_span_gate)
    )
    trace: dict[str, Any] = {
        "mode": "rdm_hybrid",
        "blocks_total": len(page.blocks),
        "tables_total": len(page.tables),
        "visible_chars": len(page.full_visible_text),
        "title": (page.title or "")[:120],
        "fields": {},
    }

    # -----------------------------------------------------------------------
    # Path 1: Complex schema (array_of_objects / nested_object) ->
    #         RDM Level 1 selects exact table/card container/block,
    #         then System 2 extracts exact JSON ONLY from that short container!
    # -----------------------------------------------------------------------
    if _schema_is_complex(eff_schema):
        container_opts: list[tuple[str, str]] = []  # (label, serialized_content)
        for tbl in page.tables[:20]:
            hdr = " | ".join(tbl["headers"][:8]) if tbl["headers"] else "(no header)"
            sample_rows = "\n".join(" | ".join(r[:8]) for r in tbl["rows"][:25])
            lbl = f"TABLE {tbl['tid']} ({len(tbl['rows'])} rows, headers: {hdr[:80]})"
            full_t = f"TABLE {tbl['tid']} headers: {tbl['headers']}\n" + "\n".join(
                f"Row {i}: {r}" for i, r in enumerate(tbl["rows"][:120])
            )
            container_opts.append((lbl.replace("\n", " "), full_t))
        for rr in page.repeated_records[:20]:
            sample = rr["items"][0]["text"][:100] if rr["items"] else ""
            lbl = f"REPEATED_LIST {rr['rid']} ({rr['count']}x <{rr['item_tag']} class={rr['item_class']}>) sample: {sample}"
            full_r = f"REPEATED_LIST {rr['rid']} ({rr['count']} items):\n" + "\n".join(
                f"Item {it['index']}: {it['text']}" + (f" | links={it['links']}" if it["links"] else "")
                for it in rr["items"]
            )
            container_opts.append((lbl.replace("\n", " "), full_r))
        # Also include top non-cookie semantic blocks
        for b in [x for x in page.blocks if "cookie" not in x.noise_tags][:24]:
            lbl = f"BLOCK {b.bid} (<{b.tag}> {b.heading[:40]}) | {b.text[:120]}"
            # Include attributes inside this block (e.g. <source src=... type=...>)
            b_attrs = [a for a in page.attr_nodes if a.block_id == b.bid][:40]
            attr_s = "\nAttributes:\n" + "\n".join(
                f"<{a.tag} {a.attr}={a.value!r}> ({a.context[:40]})" for a in b_attrs
            ) if b_attrs else ""
            container_opts.append((lbl.replace("\n", " "), f"BLOCK {b.bid}:\n{b.text[:10000]}{attr_s}"))

        if len(container_opts) >= 2 and len(page.full_visible_text) > 38000:
            state = f"URL: {page.url}\nTitle: {page.title}"
            q = f"Which container (table, repeated list, or content block) holds the records requested by: {query or json.dumps(list(props.keys()))}?"
            t_res = await decide_tournament_16(
                client,
                page_key,
                state=state,
                question=q,
                substantive_options=[c[0] for c in container_opts[:64]],
                absent_option=None,
                thinking=s1_thinking,
            )
            win_c = t_res["cand_index"]
            pmax = t_res["confidence"]
            chosen = [win_c] if win_c is not None else [0]
            for ri, rp in t_res["runners"]:
                if rp >= max(0.08, 0.20 * pmax) and len(chosen) < 3:
                    chosen.append(ri)
            focused_context = "\n\n".join(container_opts[i][1] for i in chosen)
            if re.search(r"(video|audio|source|image|img|src|href|link|media|poster|url|width|height|preload|form|input|placeholder|button)", query, re.I):
                all_b_attrs = [
                    a for a in page.attr_nodes
                    if a.attr in ("src", "href", "alt", "type", "poster", "data-src", "width", "height", "preload", "controls", "method", "name", "placeholder", "action")
                ][:100]
                if all_b_attrs:
                    focused_context += "\n\n[HTML Media & Link Attributes]\n" + "\n".join(
                        f"- <{a.tag} {a.attr}={a.value!r}"
                        + (f" resolved={a.resolved_url}" if a.resolved_url and a.resolved_url != a.value else "")
                        + f"> | {a.context[:70]}"
                        for a in all_b_attrs
                    )
            trace["complex_containers_selected"] = [container_opts[i][0][:80] for i in chosen]
        else:
            non_cookie = [b.bid for b in page.blocks if "cookie" not in b.noise_tags]
            focused_context = _format_block_state(page, non_cookie or [b.bid for b in page.blocks], max_chars=42000, include_attrs=True)
            trace["complex_containers_selected"] = ["compact_full_with_attrs"]

        sys_prompt = (
            "You are a precise structured web data extractor. "
            "Extract ONLY from the focused page container, tables, and HTML attributes below. "
            "Copy strings VERBATIM as written in the page (preserve exact capitalization, units/words like 'percent' instead of '%', "
            "currency suffixes, and original phrasing — NEVER paraphrase or abbreviate). Preserve display order, "
            "apply any requested filter strictly, and return [] or null if no items match. Output ONLY valid JSON matching the schema."
        )
        clipped_focus = _clip_context_for_s2(focused_context, schema, query, hard_char_cap=42000, max_out_tokens=3072)
        user_prompt = (
            (f"Instruction:\n{query}\n\n" if query else "")
            + f"JSON Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            + f"Focused Container (URL: {page.url}):\n{clipped_focus}\n\nReturn ONLY valid JSON:"
        )
        content, s2_raw_meta = await client.generate_s2(
            page_key,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            json_schema=raw_schema,
            max_tokens=3072,
            temperature=0.0,
            enable_thinking=False,
        )
        parsed = _parse_json_lenient(content)
        coerced_complex = _coerce_parsed_by_schema(parsed, eff_schema)
        if s2_gate_mode == "paired_dual":
            u_c = (s2_raw_meta or {}).get("usage") or {}
            trace["paired_dual"] = {
                "route": "fixed_s2",
                "p_span": None,
                "legacy_rule_to_s2": True,
                "s1_pred": None,
                "s2_pred": coerced_complex,
                "s2_prompt_tokens": int(u_c.get("prompt_tokens") or 0),
                "s2_completion_tokens": int(u_c.get("completion_tokens") or 0),
            }
        return coerced_complex, trace

    # -----------------------------------------------------------------------
    # Path 2: Flat / Typed Scalar / Enum / Multi-Value Array Schemas
    #         (Zyte-140, SWDE-800, Expanded-SWDE, NewsXLM, LiveWeb-IE, ~71% Web-Extract)
    # -----------------------------------------------------------------------
    task_desc = query or ("Extract fields: " + ", ".join(props.keys()))
    if query and allow_s2_span:
        # Query-aware RDM selection for Web-Extract: full clean content up to 38K chars;
        # on huge >38K-char docs, score ALL blocks across the entire document + RDM System 1 choice!
        full_q_desc = query + " " + " ".join(f"{k} {v.get('description', '')}" for k, v in props.items())
        selected_bids = await _rdm_select_blocks_query(client, page_key, page, full_q_desc, max_chars=38000)
    else:
        _GENERIC_SCHEMA_TOKS = {
            "price", "sku", "availability", "stock", "title", "name", "date", "publication",
            "text", "body", "url", "link", "href", "value", "values", "item", "items", "main",
            "overview", "general", "information", "details", "summary", "profile", "page", "topic", "entity",
        }
        schema_htoks = {
            t
            for k in props.keys()
            for seg in k.split("|")[-2:]
            for t in re.findall(r"[a-zA-Z]{4,}|[\u4e00-\u9fff]{2,}", seg.lower())
            if t not in _GENERIC_SCHEMA_TOKS
        }
        selected_bids = await _rdm_select_blocks(
            client, page_key, page, task_desc, max_selected=8, schema_field_terms=schema_htoks
        )
    selected_set = set(selected_bids)
    trace["selected_bids"] = selected_bids

    # Build ONE byte-identical shared page state prefix for ALL fields on this page!
    shared_state = _format_block_state(
        page,
        selected_bids,
        max_chars=42000 if (query and allow_s2_span) else 15000,
        include_attrs=bool(query),
    )

    # Zero-Dead-End Backtracking pool: unselected non-cookie blocks available if Layer 2 returns NONE or conf < 0.45
    all_non_cookie_bids = [b.bid for b in page.blocks if "cookie" not in b.noise_tags]
    unselected_bids = [bid for bid in all_non_cookie_bids if bid not in selected_set]
    fallback_set = set(unselected_bids[:16])
    fallback_state = (
        _format_block_state(page, unselected_bids[:16], max_chars=15000, include_attrs=bool(query))
        if fallback_set
        else ""
    )

    # Detect stock/availability snippets once if any enum/stock field requested
    def _stock_state() -> str:
        stock_lines = []
        for mn in page.meta_nodes:
            if STOCK_KEY_RE.search(mn.key) or STOCK_KEY_RE.search(mn.value):
                stock_lines.append(f"[{mn.source}:{mn.key}] {mn.value}")
        for tn in page.text_nodes:
            if STOCK_KEY_RE.search(tn.text) and len(tn.text) <= 120:
                fl = f" ({','.join(tn.flags)})" if tn.flags else ""
                stock_lines.append(f"[DOM<{tn.tag}>{fl}] {tn.text}")
        if not stock_lines:
            return shared_state
        return shared_state + "\n\n[Availability / Stock / Button Signals]\n" + "\n".join(stock_lines[:30])

    result: dict[str, Any] = {}

    async def solve_field(fname: str, fschema: dict[str, Any], warm_prefix: bool = False) -> tuple[str, Any, dict[str, Any]]:
        ftype = _primary_type(fschema)
        fdesc = fschema.get("description") or fschema.get("title") or ""
        nullable = _is_nullable(fschema)

        # ---- Case 2A: Closed Enum (e.g. Zyte availability: InStock / OutOfStock / null) ----
        if "enum" in fschema:
            enum_vals = list(fschema["enum"])
            if len(enum_vals) == 1:
                return fname, enum_vals[0], {"type": "enum", "conf": 1.0, "choice": enum_vals[0]}
            opt_labels = []
            for ev in enum_vals:
                if ev == "InStock":
                    opt_labels.append("InStock: use when the main product is explicitly available, purchasable, or in stock (e.g., Add to Cart / In Stock)")
                elif ev == "OutOfStock":
                    opt_labels.append("OutOfStock: use when the main product is explicitly unavailable, sold out, or out of stock")
                elif ev is None:
                    opt_labels.append("null: use when stock status or value is not stated and cannot be determined")
                else:
                    opt_labels.append(str(ev))
            st = _stock_state() if "avail" in fname.lower() or "stock" in fname.lower() else shared_state
            q = f"What is the exact value of `{fname}` ({fdesc}) for the main entity on this page?"
            r = await client.decide(page_key, kind="choice", state=st, question=q, options=opt_labels, thinking=s1_thinking)
            ci = r["choice_index"]
            return fname, enum_vals[ci], {"type": "enum", "conf": round(r["probabilities"][ci], 4), "choice": enum_vals[ci]}

        # ---- Case 2A-Bool: Boolean Scalar ----
        if ftype == "boolean":
            bool_vals: list[Any] = [True, False, None] if nullable else [True, False]
            bool_labels = [
                f"true: `{fname}` ({fdesc}) is explicitly true, yes, supported, or enabled on this page",
                f"false: `{fname}` ({fdesc}) is explicitly false, no, unsupported, or disabled on this page",
            ]
            if nullable:
                bool_labels.append(f"null: `{fname}` ({fdesc}) is not stated and cannot be determined from the page")
            q = f"Based strictly on the page content, what is the boolean value of `{fname}` ({fdesc})?"
            r = await client.decide(page_key, kind="choice", state=shared_state, question=q, options=bool_labels, thinking=s1_thinking)
            ci = int(r["choice_index"])
            return fname, bool_vals[ci], {"type": "boolean", "conf": round(float(r["probabilities"][ci]), 4), "choice": bool_vals[ci]}

        # ---- Case 2B: Numeric / Price Scalar ----
        if ftype in ("number", "integer"):
            is_price_like = bool(PRICE_KEY_RE.search(_camel_split(fname) + " " + fdesc))
            cands = list(_build_price_candidates(page, selected_set, max_opts=24))
            if not is_price_like or len(cands) < 8:
                seen_nums = {c[1] for c in cands}
                for tn in page.text_nodes:
                    if tn.block_id not in selected_set or not tn.text or len(tn.text) > 220:
                        continue
                    for nm in re.finditer(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", tn.text):
                        num_s = nm.group(1)
                        if ftype == "integer" and "." in num_s:
                            continue
                        if num_s in seen_nums or len(num_s.lstrip("-")) > 12:
                            continue
                        seen_nums.add(num_s)
                        ctx_s = f" | label={tn.label_ctx[:60]}" if tn.label_ctx else ""
                        lbl_n = f"{num_s} (from <{tn.tag}{ctx_s}> {tn.text[:90]})".replace("\n", " ")
                        cands.append((lbl_n, num_s))
                        if len(cands) >= 30:
                            break
                    if len(cands) >= 30:
                        break
            if not cands:
                return fname, None if nullable else 0, {"type": "numeric_empty"}
            if not nullable and len(cands) == 1:
                chosen_str = cands[0][1]
                try:
                    v0: Any = int(Decimal(chosen_str)) if ftype == "integer" else float(Decimal(chosen_str))
                except Exception:
                    v0 = chosen_str
                return fname, v0, {
                    "type": "numeric",
                    "conf": 1.0,
                    "choice": v0,
                    "none_prob": 0.0,
                    "rounds": 0,
                    "candidates": [{"slot": "A", "cand_index": 0, "value": chosen_str, "label": cands[0][0], "prob": 1.0}],
                }
            q = (
                f"Which candidate is the exact `{fname}` ({fdesc}) of the main entity on this page? "
                "Ignore strikethrough/original prices, shipping fees, product weights, and recommended/other products."
            )
            tr = await decide_tournament_16(
                client,
                page_key,
                state=shared_state,
                question=q,
                substantive_options=[c[0] for c in cands],
                absent_option=ABSENT_OPTION if nullable else None,
                thinking=s1_thinking,
            )
            c_idx = tr["cand_index"]
            conf = tr["confidence"]
            if fallback_set and (c_idx is None or conf < 0.50):
                fb_p = _build_price_candidates(page, selected_set | fallback_set, max_opts=30)
                if len(fb_p) > len(cands):
                    fb_tr = await decide_tournament_16(
                        client,
                        page_key,
                        state=_format_block_state(page, sorted(selected_set | fallback_set, key=lambda x: int(x[1:])), max_chars=15000),
                        question=q,
                        substantive_options=[c[0] for c in fb_p],
                        absent_option=ABSENT_OPTION if nullable else None,
                        thinking=s1_thinking,
                    )
                    if fb_tr["cand_index"] is not None and (c_idx is None and fb_tr["confidence"] >= 0.48 or (c_idx is not None and fb_tr["confidence"] >= conf + 0.12)):
                        cands = fb_p
                        tr = fb_tr
                        c_idx = fb_tr["cand_index"]
                        conf = fb_tr["confidence"]
            cand_trace = _format_tournament_candidates_trace(cands, tr, nullable)
            if c_idx is None:
                return fname, None, {
                    "type": "numeric",
                    "conf": round(conf, 4),
                    "choice": None,
                    "none_prob": round(float(tr.get("none_prob", 0.0)), 6),
                    "rounds": tr["rounds"],
                    "candidates": cand_trace,
                }
            chosen_str = cands[c_idx][1]
            try:
                val: Any = int(Decimal(chosen_str)) if ftype == "integer" else float(Decimal(chosen_str))
            except Exception:
                val = chosen_str
            return fname, val, {
                "type": "numeric",
                "conf": round(conf, 4),
                "choice": val,
                "none_prob": round(float(tr.get("none_prob", 0.0)), 6),
                "rounds": tr["rounds"],
                "candidates": cand_trace,
            }

        # ---- Case 2C: Multi-Value Primitive Array (SWDE / Expanded-SWDE / NewsXLM / LiveWeb-IE lists & URL arrays) ----
        if ftype == "array":
            is_url_arr = _is_url_property(fname, fdesc, fschema, len(props))
            # Strip `"All X values of the main Y record..."` wording artifact so single-record schemas never trigger
            # multi-record listing `GROUP` bias; preserve `LiveWeb-IE` & `Web-Extract` descriptions verbatim!
            fdesc_eff = re.sub(
                r"^All\s+(.+?)\s+values\s+of\s+the\s+main\s+",
                r"Exact \1 of the main ",
                fdesc,
                flags=re.I,
            )
            is_single_record_detail = (not query) and bool(
                re.search(r"\b(?:of the main [\w\-]+ record|of the news article)", fdesc, re.I)
            )
            fn_norm = fname.strip().lower()
            is_open_multi_list_attr = bool(
                re.search(
                    r"(?:actor|cast|starring|author|writer|director|producer|genre|tag|categor|keyword|topic|"
                    r"feature|amenit|course|major|program|degree|department|award|language|ingredient|review|"
                    r"comment|link|urls|images|photos|items|results|records|entries)",
                    fn_norm,
                )
                or (fn_norm.endswith("s") and not fn_norm.endswith(("ss", "us", "is", "status")))
            )
            allow_groups_c2c = (not is_single_record_detail) or is_open_multi_list_attr

            if is_url_arr:
                cands = _build_url_array_candidates(
                    page, selected_set, fname, fdesc_eff, max_opts=195, include_groups=allow_groups_c2c
                )
            else:
                cands = _build_swde_field_candidates(
                    page, selected_set, fname, fdesc_eff, max_opts=220, include_groups=allow_groups_c2c
                )
            if not cands and fallback_set:
                cands = (
                    _build_url_array_candidates(
                        page, fallback_set, fname, fdesc_eff, max_opts=160, include_groups=allow_groups_c2c
                    )
                    if is_url_arr
                    else _build_swde_field_candidates(
                        page, fallback_set, fname, fdesc_eff, max_opts=180, include_groups=allow_groups_c2c
                    )
                )
            if not cands:
                return fname, [], {"type": "array_empty"}
            if is_url_arr:
                if allow_groups_c2c:
                    q = (
                        f"Select the repeating ATTR_GROUP (if multiple items exist) or single attribute/URL node containing the exact `{fname}` ({fdesc_eff}) "
                        "for the main record or list on this page. Pick NONE if absent."
                    )
                else:
                    q = (
                        f"Which visible URL text node or link attribute contains the exact `{fname}` ({fdesc_eff}) "
                        "of the main record on this page? Pick NONE if absent."
                    )
            elif allow_groups_c2c:
                q = (
                    f"Select the repeating GROUP (when all listed items are valid `{fname}` values) or single DOM value node "
                    f"containing the exact `{fname}` ({fdesc_eff}) of the main record on this page. "
                    "Pick ONLY clean values (not field labels or unrelated items). Pick NONE if absent."
                )
            else:
                q = (
                    f"Which DOM node contains the exact `{fname}` ({fdesc_eff}) of the main record on this page? "
                    "Pick ONLY the clean value (not field labels, navigation tabs, or unrelated items). Pick NONE if absent."
                )
            active_state = shared_state
            opts_arr = [ABSENT_OPTION] + [c[0] for c in cands]
            r_arr = await client.decide(
                page_key, kind="choice", state=active_state, question=q, options=opts_arr, thinking=s1_thinking
            )
            probs_arr = [float(p) for p in r_arr["probabilities"]]
            ci_arr = int(r_arr["choice_index"])
            c_idx = None if ci_arr == 0 else (ci_arr - 1)
            conf = probs_arr[ci_arr]
            runners_arr = sorted(
                [(idx - 1, probs_arr[idx]) for idx in range(1, len(opts_arr)) if (idx - 1) != c_idx],
                key=lambda x: -x[1],
            )[:10]
            used_fallback = False

            # RDM 2.1 Epistemic Separation (`EXPAND_SCOPE` vs `ABSTAIN_NULL`):
            # Only expand to unselected blocks if Layer 2 abstained WITHOUT high-confidence global empty certainty!
            if fallback_set and c_idx is None and conf < 0.88:
                fb_cands = (
                    _build_url_array_candidates(
                        page, fallback_set, fname, fdesc_eff, max_opts=150, include_groups=allow_groups_c2c
                    )
                    if is_url_arr
                    else _build_swde_field_candidates(
                        page, fallback_set, fname, fdesc_eff, max_opts=180, include_groups=allow_groups_c2c
                    )
                )
                if fb_cands:
                    fb_opts = [ABSENT_OPTION] + [c[0] for c in fb_cands]
                    fb_r = await client.decide(
                        page_key, kind="choice", state=fallback_state, question=q, options=fb_opts, thinking=s1_thinking
                    )
                    fb_probs = [float(p) for p in fb_r["probabilities"]]
                    fb_ci = int(fb_r["choice_index"])
                    fb_idx = None if fb_ci == 0 else (fb_ci - 1)
                    fb_conf = fb_probs[fb_ci]
                    if fb_idx is not None and fb_conf >= 0.60:
                        cands = fb_cands
                        c_idx = fb_idx
                        conf = fb_conf
                        runners_arr = sorted(
                            [(idx - 1, fb_probs[idx]) for idx in range(1, len(fb_opts)) if (idx - 1) != fb_idx],
                            key=lambda x: -x[1],
                        )[:10]
                        active_state = fallback_state
                        used_fallback = True

            if c_idx is None:
                return fname, [], {"type": "array_abstain", "conf": round(conf, 4), "choice": [], "fb": used_fallback}
            chosen_lbl, kind, vals, chosen_xp = cands[c_idx]
            picked = list(vals)

            # RDM 2.1 `SPLIT_AND_FILTER` + Exact O(m^2) GFM Bayes Set Decoding on Impure / Filtered Text Groups:
            has_filter_pred = bool(
                query
                and re.search(
                    r"\b(where|only\s+those|filtered\s+by|without|matching|eligible|affiliated|published\s+in|"
                    r"between|above|below|more\s+than|less\s+than|at\s+least|at\s+most)\b",
                    (query + " " + fdesc_eff).lower(),
                )
            )
            is_optional_news_meta = bool(
                re.search(r"\bof the news article\b", fdesc, re.I) and fn_norm in ("author", "tag", "tags", "authors")
            )
            if kind in ("group", "attr_group"):
                if is_optional_news_meta:
                    # Fast 1-pass group-level verification before member-level split so site-wide nav menus drop to [] in 1 call!
                    gq = (
                        f"Candidate group: {chosen_lbl[:220]}\n"
                        f"Are these items explicit article-specific `{fname}` ({fdesc_eff}) attached to THIS news article "
                        "(YES), rather than a site-wide navigation menu, section header bar, breadcrumb trail, social/share links, or footer (NO)?"
                    )
                    gr = await client.decide(page_key, kind="noul", state=active_state, question=gq)
                    if float(gr["probabilities"][1]) < 0.50:
                        return fname, [], {"type": f"array_{kind}_gfm_abstain", "conf": round(conf, 4)}
                need_split = kind == "group" and (
                    (has_filter_pred and 2 <= len(picked) <= 40)
                    or (is_optional_news_meta and conf < 0.65 and len(picked) <= 20)
                    or (conf < 0.35 and 2 <= len(picked) <= 16)
                )
                if need_split:
                    dedup_items: list[str] = []
                    for it_v in picked:
                        if it_v and it_v not in dedup_items:
                            dedup_items.append(it_v)
                    probe_items = dedup_items[:32]

                    async def probe_group_member(v_txt: str) -> float:
                        mq = (
                            f"Does {v_txt!r} strictly belong to the requested `{fname}` ({fdesc_eff}) on this page "
                            "(and NOT navigation, footer, site name, share button, or an item failing the condition)?"
                        )
                        nr = await client.decide(page_key, kind="noul", state=active_state, question=mq)
                        return float(nr["probabilities"][1])

                    m_probs = list(await asyncio.gather(*(probe_group_member(v) for v in probe_items)))
                    if os.environ.get("JEV_SET_DECODER", "gfm").lower() == "threshold05":
                        keep_idxs = [ii for ii, pv in enumerate(m_probs) if pv >= 0.50]
                        gfm_meta = {"decoder": "threshold05"}
                    else:
                        p_emp_prior = max(0.0, 1.0 - conf) if (is_optional_news_meta or conf < 0.50) else None
                        keep_idxs, _, gfm_meta = gfm_decode_set(m_probs, p_empty_override=p_emp_prior)
                    filtered = [probe_items[i] for i in keep_idxs]
                    return fname, filtered, {
                        "type": f"array_{kind}_split_gfm",
                        "conf": round(conf, 4),
                        "orig_count": len(picked),
                        "count": len(filtered),
                        "gfm": gfm_meta,
                        "fb": used_fallback,
                    }

                return fname, picked, {
                    "type": f"array_{kind}",
                    "conf": round(conf, 4),
                    "count": len(picked),
                    "cands": len(cands),
                    "fb": used_fallback,
                }

            # Single leaf node chosen: verify optional empty-field false fill OR expand same-parent siblings via GFM!
            if is_optional_news_meta and conf < 0.92:
                vq = (
                    f"Is {picked[0]!r} (from DOM node `{chosen_lbl[:130]}`) truly an explicit `{fname}` ({fdesc_eff}) "
                    "of THIS specific news article (and NOT a site section, top navigation link, breadcrumb, footer, or unrelated UI label)?"
                )
                vr = await client.decide(page_key, kind="noul", state=active_state, question=vq)
                if float(vr["probabilities"][1]) < 0.52:
                    return fname, [], {"type": "array_node_gfm_abstain", "conf": round(conf, 4)}

            pmax = conf
            chosen_parent = chosen_xp.rsplit("/", 1)[0] if "/" in chosen_xp else ""
            runner_cidxs: list[int] = []
            for r_gi, r_prob in runners_arr:
                if (
                    cands[r_gi][1] == "node"
                    and (not chosen_xp or cands[r_gi][3] != chosen_xp)
                    and r_prob >= max(0.08, 0.22 * pmax)
                ):
                    runner_cidxs.append(r_gi)
            is_multi_list_attr = bool(
                re.search(
                    r"(cast|actor|star|credit|genre|author|writer|producer|director|tag|keyword|categor|"
                    r"facilit|program|major|sport|ingredient|quote|paper|item|member|list|recommend|related|"
                    r"language|countr|location|production\s*co|company|award|sound\s*mix|color)",
                    (fname + " " + fdesc_eff).lower(),
                )
            )
            chosen_tag_pref = chosen_lbl.split()[0].split("[")[0].rstrip(">")
            if chosen_parent and allow_groups_c2c:
                sibs = [
                    gi
                    for gi in range(len(cands))
                    if gi != c_idx
                    and cands[gi][1] == "node"
                    and gi not in runner_cidxs
                    and cands[gi][3] != chosen_xp
                    and (cands[gi][3].rsplit("/", 1)[0] if "/" in cands[gi][3] else "") == chosen_parent
                ]
                if len(sibs) <= 8:
                    runner_cidxs.extend(sibs[:6])
                elif is_multi_list_attr and len(sibs) <= 28:
                    same_tag_sibs = [gi for gi in sibs if cands[gi][0].startswith(chosen_tag_pref)]
                    runner_cidxs.extend((same_tag_sibs or sibs)[:22])
            elif chosen_parent:
                sibs = [
                    gi
                    for gi in range(len(cands))
                    if gi != c_idx
                    and cands[gi][1] == "node"
                    and gi not in runner_cidxs
                    and cands[gi][3] != chosen_xp
                    and (cands[gi][3].rsplit("/", 1)[0] if "/" in cands[gi][3] else "") == chosen_parent
                ]
                if len(sibs) <= 8:
                    runner_cidxs.extend(sibs[:5])

            runners = runner_cidxs[:22] if (allow_groups_c2c and is_multi_list_attr) else runner_cidxs[:6]
            if runners:
                async def check_runner_prob(gi: int) -> float:
                    val_txt = cands[gi][2][0]
                    nq = (
                        f"Already extracted `{fname}` = {picked[0]!r}. "
                        f"Is {val_txt!r} ({cands[gi][0][:100]}) ALSO another valid `{fname}` value "
                        f"of the SAME main record (not a different field, label, fax, or unrelated item)?"
                    )
                    nr = await client.decide(page_key, kind="noul", state=active_state, question=nq)
                    return float(nr["probabilities"][1])

                r_probs = list(await asyncio.gather(*(check_runner_prob(gi) for gi in runners)))
                # Jointly decode [anchor_leaf] + runners via Exact O(m^2) GFM Bayes Set Decoder!
                all_vals = [picked[0]] + [cands[gi][2][0] for gi in runners]
                all_probs = [max(0.65, conf)] + r_probs
                if os.environ.get("JEV_SET_DECODER", "gfm").lower() == "threshold05":
                    keep_idxs = [ii for ii, pv in enumerate(all_probs) if pv >= 0.50]
                else:
                    keep_idxs, _, _ = gfm_decode_set(all_probs)
                picked_gfm: list[str] = []
                for ki in keep_idxs:
                    v_k = all_vals[ki]
                    if v_k and v_k not in picked_gfm:
                        picked_gfm.append(v_k)
                if picked_gfm:
                    picked = picked_gfm

            return fname, picked, {
                "type": "array_node_gfm",
                "conf": round(conf, 4),
                "count": len(picked),
                "cands": len(cands),
                "fb": used_fallback,
            }

        # ---- Case 2D: SKU / Identifier / URL / General String Scalar ----
        is_sku = bool(
            SKU_FIELD_RE.search(fname)
            or ((len(props) <= 1 or fname.strip().lower() in _GENERIC_PLACEHOLDER_FN) and SKU_FIELD_RE.search(fdesc))
        )
        is_url = _is_url_property(fname, fdesc, fschema, len(props))
        if is_sku:
            cands_s = _build_sku_candidates(page, selected_set, max_opts=45)
            if not cands_s:
                return fname, None if nullable else "", {"type": "sku_empty"}
            q = (
                f"Which candidate is the exact `{fname}` ({fdesc}) of the main product? "
                "Prefer the primary product SKU / Product Code / Ref / ASIN / GTIN / EAN "
                "(explicit visible SKU/Product-Code label, primary Product JSON-LD sku/productID, form product_id, or canonical URL ID); "
                "ignore internal sub-offer/category tokens, tracking/session IDs, and generic model names when a SKU exists."
            )
            tr = await decide_tournament_16(
                client,
                page_key,
                state=shared_state,
                question=q,
                substantive_options=[c[0] for c in cands_s],
                absent_option=ABSENT_OPTION if nullable else None,
                thinking=s1_thinking,
            )
            c_idx = tr["cand_index"]
            s_conf = tr["confidence"]
            if fallback_set and (c_idx is None or s_conf < 0.50):
                fb_s = _build_sku_candidates(page, selected_set | fallback_set, max_opts=45)
                if len(fb_s) > len(cands_s):
                    fb_tr = await decide_tournament_16(
                        client,
                        page_key,
                        state=_format_block_state(page, sorted(selected_set | fallback_set, key=lambda x: int(x[1:])), max_chars=15000),
                        question=q,
                        substantive_options=[c[0] for c in fb_s],
                        absent_option=ABSENT_OPTION if nullable else None,
                        thinking=s1_thinking,
                    )
                    if fb_tr["cand_index"] is not None and (c_idx is None and fb_tr["confidence"] >= 0.48 or (c_idx is not None and fb_tr["confidence"] >= s_conf + 0.12)):
                        cands_s = fb_s
                        tr = fb_tr
                        c_idx = fb_tr["cand_index"]
                        s_conf = fb_tr["confidence"]
            if c_idx is None:
                return fname, None, {"type": "sku", "conf": round(s_conf, 4), "choice": None}
            val = cands_s[c_idx][1]
            return fname, val, {"type": "sku", "conf": round(s_conf, 4), "choice": val}

        if is_url:
            url_cands_4 = _build_url_array_candidates(
                page, selected_set, fname, fdesc, max_opts=64, include_groups=False
            )
            attr_cands = [(lbl, vals[0]) for lbl, _, vals, _ in url_cands_4 if vals]
            if attr_cands:
                q = f"Which attribute/URL (raw attribute value vs full resolved URL) is the exact `{fname}` ({fdesc}) requested by: {query or fname}?"
                tr = await decide_tournament_16(
                    client,
                    page_key,
                    state=shared_state,
                    question=q,
                    substantive_options=[c[0] for c in attr_cands],
                    absent_option=ABSENT_OPTION if nullable else None,
                    thinking=s1_thinking,
                    warm_prefix_first=warm_prefix,
                )
                c_idx = tr["cand_index"]
                u_conf = tr["confidence"]
                if fallback_set and (c_idx is None or u_conf < 0.45):
                    fb_u4 = _build_url_array_candidates(
                        page, selected_set | fallback_set, fname, fdesc, max_opts=64, include_groups=False
                    )
                    fb_ac = [(lbl, vals[0]) for lbl, _, vals, _ in fb_u4 if vals]
                    if len(fb_ac) > len(attr_cands):
                        fb_tr = await decide_tournament_16(
                            client,
                            page_key,
                            state=_format_block_state(
                                page, sorted(selected_set | fallback_set, key=lambda x: int(x[1:])), max_chars=15000
                            ),
                            question=q,
                            substantive_options=[c[0] for c in fb_ac],
                            absent_option=ABSENT_OPTION if nullable else None,
                            thinking=s1_thinking,
                        )
                        if fb_tr["cand_index"] is not None and (
                            (c_idx is None and fb_tr["confidence"] >= 0.48)
                            or (c_idx is not None and fb_tr["confidence"] >= u_conf + 0.12)
                        ):
                            attr_cands = fb_ac
                            c_idx = fb_tr["cand_index"]
                            u_conf = fb_tr["confidence"]
                if c_idx is None:
                    return fname, None, {"type": "url", "conf": round(u_conf, 4)}
                return fname, attr_cands[c_idx][1], {"type": "url", "conf": round(u_conf, 4)}

        # General string scalar (DOM nodes in document order via 1-pass exact logprobs + EXPAND_SCOPE + Layer 3 Micro-Span!)
        cands_g = _build_swde_field_candidates(page, selected_set, fname, fdesc, max_opts=127, include_groups=False)
        node_cands = [(lbl, vals[0]) for lbl, k, vals, _ in cands_g if k == "node"]
        if not node_cands and fallback_set:
            cands_g = _build_swde_field_candidates(page, fallback_set, fname, fdesc, max_opts=127, include_groups=False)
            node_cands = [(lbl, vals[0]) for lbl, k, vals, _ in cands_g if k == "node"]
        if not node_cands:
            return fname, None if nullable else "", {"type": "str_empty"}
        q = f"Which DOM node contains the exact `{fname}` ({fdesc}) requested by: {query or fname}?"
        opts_g = ([ABSENT_OPTION] if nullable else []) + [c[0] for c in node_cands]
        if len(opts_g) == 1:
            c_idx = 0
            conf = 1.0
        else:
            r_g = await client.decide(
                page_key, kind="choice", state=shared_state, question=q, options=opts_g, thinking=s1_thinking
            )
            probs_g = [float(p) for p in r_g["probabilities"]]
            ci_g = int(r_g["choice_index"])
            c_idx = (None if ci_g == 0 else ci_g - 1) if nullable else ci_g
            conf = probs_g[ci_g]
        if fallback_set and (c_idx is None and conf < 0.88):
            fb_g = _build_swde_field_candidates(page, fallback_set, fname, fdesc, max_opts=127, include_groups=False)
            fb_nodes = [(lbl, vals[0]) for lbl, k, vals, _ in fb_g if k == "node"]
            if fb_nodes:
                fb_opts_g = ([ABSENT_OPTION] if nullable else []) + [c[0] for c in fb_nodes]
                if len(fb_opts_g) == 1:
                    fb_cidx = 0
                    fb_cg = 1.0
                else:
                    fb_rg = await client.decide(
                        page_key, kind="choice", state=fallback_state, question=q, options=fb_opts_g, thinking=s1_thinking
                    )
                    fb_pg = [float(p) for p in fb_rg["probabilities"]]
                    fb_cig = int(fb_rg["choice_index"])
                    fb_cidx = (None if fb_cig == 0 else fb_cig - 1) if nullable else fb_cig
                    fb_cg = fb_pg[fb_cig]
                if fb_cidx is not None and fb_cg >= 0.58:
                    node_cands = fb_nodes
                    c_idx = fb_cidx
                    conf = fb_cg
        if c_idx is None:
            return fname, None, {"type": "str", "conf": round(conf, 4), "choice": None}
        chosen_lbl, chosen_txt = node_cands[c_idx]
        if query and not re.search(r"\b(title|headline|name)\b", (fname + " " + fdesc).lower()):
            chosen_txt = await refine_span_s1(
                client,
                page_key,
                chosen_text=chosen_txt,
                node_label_ctx=chosen_lbl[:110],
                field_name=fname,
                field_desc=fdesc,
                query=query,
                is_qa=True,
                thinking=s1_thinking,
            )
        return fname, chosen_txt, {"type": "str", "conf": round(conf, 4), "len": len(chosen_txt)}

    async def _run_focused_s2_branch() -> tuple[Any, dict[str, Any]]:
        sys_prompt = (
            "You are a precise structured web extractor. Extract ONLY from the focused selected page blocks, Markdown tables, and HTML attributes below. "
            "Copy strings VERBATIM as written in the page (preserve exact capitalization, units/words like 'percent' instead of '%', "
            "currency suffixes like 'US', code formatting, and original phrasing — NEVER paraphrase or abbreviate). "
            "Follow every literal relative-vs-full URL, display order, and filtering instruction strictly. "
            "When the instruction asks for an HTML attribute like literal `src`, `href`, `width`, `height`, `preload`, `placeholder`, `action`, or `method`, copy the exact attribute value as written. "
            "Return ONLY a valid JSON object matching the JSON Schema."
        )
        clipped_shared = _clip_context_for_s2(shared_state, raw_schema, query, hard_char_cap=38000, max_out_tokens=3072)
        user_prompt = (
            (f"Instruction:\n{query}\n\n" if query else "")
            + f"JSON Schema:\n{json.dumps(raw_schema, ensure_ascii=False)}\n\n"
            + f"Selected Blocks:\n{clipped_shared}\n\nReturn ONLY valid JSON:"
        )
        t0_s2 = _time_mod.perf_counter()
        content, raw_meta = await client.generate_s2(
            page_key,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            json_schema=raw_schema,
            max_tokens=3072,
            temperature=0.0,
            enable_thinking=False,
        )
        dt_s2 = _time_mod.perf_counter() - t0_s2
        u_s2 = (raw_meta or {}).get("usage") or {}
        parsed = _parse_json_lenient(content)
        return _coerce_parsed_by_schema(parsed, eff_schema), {
            "latency_s": round(dt_s2, 4),
            "prompt_tokens": int(u_s2.get("prompt_tokens") or 0),
            "completion_tokens": int(u_s2.get("completion_tokens") or 0),
        }

    async def _run_s1_fields_branch() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        s1_c0 = getattr(getattr(client, "stats", None), "s1_calls", 0)
        s1_pt0 = getattr(getattr(client, "stats", None), "s1_prompt_tokens", 0)
        s1_ct0 = getattr(getattr(client, "stats", None), "s1_completion_tokens", 0)
        t0_s1 = _time_mod.perf_counter()
        prop_items = [(k, v) for k, v in props.items() if (only_fields is None or k in only_fields)]
        if len(prop_items) >= 2:
            first_fn, first_fs = prop_items[0]
            r0 = await solve_field(first_fn, first_fs, warm_prefix=True)
            rest_r = await asyncio.gather(*(solve_field(fn, fs, warm_prefix=False) for fn, fs in prop_items[1:]))
            field_results = [r0, *rest_r]
        else:
            field_results = [await solve_field(prop_items[0][0], prop_items[0][1], warm_prefix=True)] if prop_items else []
        dt_s1 = _time_mod.perf_counter() - t0_s1
        s1_out: dict[str, Any] = {}
        s1_ftraces: dict[str, Any] = {}
        for fn, val, ftrace in field_results:
            s1_out[fn] = val
            s1_ftraces[fn] = ftrace
        s1_c1 = getattr(getattr(client, "stats", None), "s1_calls", 0)
        s1_pt1 = getattr(getattr(client, "stats", None), "s1_prompt_tokens", 0)
        s1_ct1 = getattr(getattr(client, "stats", None), "s1_completion_tokens", 0)
        return s1_out, s1_ftraces, {
            "latency_s": round(dt_s1, 4),
            "s1_calls": max(0, s1_c1 - s1_c0),
            "prompt_tokens": max(0, s1_pt1 - s1_pt0),
            "completion_tokens": max(0, s1_ct1 - s1_ct0),
        }

    def _compute_legacy_rule_to_s2(p_val: float) -> bool:
        single_fn = next(iter(props)) if len(props) == 1 else ""
        single_fs = props[single_fn] if single_fn else {}
        legacy_pure_s1 = (
            len(props) == 1
            and p_val < 0.25
            and _primary_type(single_fs) == "string"
            and (
                "enum" in single_fs
                or bool(SKU_FIELD_RE.search(single_fn + " " + (single_fs.get("description") or single_fs.get("title") or "")))
                or bool(URL_FIELD_RE.search(single_fn + " " + (single_fs.get("description") or single_fs.get("title") or "")))
            )
        )
        return not legacy_pure_s1

    async def _query_p_span() -> float:
        prop_spec = {
            k: {sk: sv for sk, sv in v.items() if sk in ("type", "description", "title", "format", "enum")}
            for k, v in list(props.items())[:24]
            if isinstance(v, dict)
        }
        nq = (
            (f"Extraction instruction: {query}\n" if query else "")
            + f"Requested JSON properties: {json.dumps(prop_spec, ensure_ascii=False)[:1800]}\n"
            + "Does satisfying this request require extracting inner substrings from prose paragraphs/code blocks, "
            + "multi-sentence synthesis/reformatting not present as verbatim standalone DOM nodes, stripping prefixes, "
            + "or applying conditional filtering (rather than copying standalone DOM text/attribute/numeric/boolean nodes)?"
        )
        nr = await client.decide(page_key, kind="noul", state=shared_state[:3500], question=nq)
        return float(nr["probabilities"][1])

    # Explicit intervention modes for controlled System-1 <-> System-2 paired experiments:
    if s2_gate_mode == "paired_dual":
        p_span = await _query_p_span()
        trace["p_span_raw"] = p_span
        trace["p_needs_s2_span"] = round(p_span, 4)
        s1_pred, s1_ftraces, s1_meta = await _run_s1_fields_branch()
        s2_pred, s2_meta = await _run_focused_s2_branch()
        trace["fields"] = s1_ftraces
        trace["paired_dual"] = {
            "route": "eligible",
            "p_span": p_span,
            "legacy_rule_to_s2": _compute_legacy_rule_to_s2(p_span),
            "s1_pred": s1_pred,
            "s2_pred": s2_pred,
            "s1_branch": s1_meta,
            "s2_branch": s2_meta,
        }
        chosen_pred = s2_pred if p_span >= span_gate_threshold else s1_pred
        trace["routed_to_s2_short_block"] = bool(p_span >= span_gate_threshold)
        return chosen_pred, trace

    if s2_gate_mode == "force_s2":
        s2_pred, _ = await _run_focused_s2_branch()
        trace["routed_to_s2_short_block"] = True
        return s2_pred, trace

    if s2_gate_mode == "force_s1":
        s1_pred, s1_ftraces, _ = await _run_s1_fields_branch()
        trace["fields"] = s1_ftraces
        return s1_pred, trace

    # Dynamic System-1 <-> System-2 confidence gate (`p_span` routing):
    # When `unlock_flat_span_gate` is enabled (default), ALL flat schemas with `allow_s2_span=True`
    # are genuinely routed by `p_span < span_gate_threshold` without the legacy single-field SKU/URL regex lock!
    if allow_s2_span and (query or unlock_eff):
        p_span = await _query_p_span()
        trace["p_span_raw"] = p_span
        trace["p_needs_s2_span"] = round(p_span, 4)
        if unlock_eff:
            is_pure_s1_freeform = p_span < span_gate_threshold
        else:
            is_pure_s1_freeform = not _compute_legacy_rule_to_s2(p_span)
        if not is_pure_s1_freeform:
            s2_pred, _ = await _run_focused_s2_branch()
            trace["routed_to_s2_short_block"] = True
            return s2_pred, trace

    s1_pred, s1_ftraces, _ = await _run_s1_fields_branch()
    result.update(s1_pred)
    trace["fields"] = s1_ftraces
    return result, trace
