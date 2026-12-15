"""Multi-Channel Deterministic HTML/DOM Parser for WebExtract-Jev & RDM.

Extracts 4 complementary channels from raw/rendered HTML:
  1. Hierarchical DOM Semantic Blocks (for RDM Level-1 pruning) + Leaf Text Nodes (verbatim for SWDE/Web-Extract)
  2. High-value HTML Attributes (@href, @src, @alt, @content, @datetime, @data-*, @type, @action, etc.)
  3. Structured Metadata & Embedded Script/URL KV (JSON-LD, Microdata, OpenGraph/meta, Script product KV, Canonical URL IDs)
  4. Repeated Structural Path Groups & Table/Card Record Clusters (for multi-value lists & array_of_objects binding)

Pure Python stdlib (zero heavy native deps), fast (~5-15ms/page), deterministic, and byte-identical across Mac & Linux.
"""

from __future__ import annotations

import html as html_lib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit


VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)
SKIP_TEXT_TAGS = frozenset({"script", "style", "svg", "template"})
NOSCRIPT_JS_WARN_RE = re.compile(
    r"^(?:please\s+)?(?:enable|turn\s+on|activate)\s+javascript|javascript\s+(?:is\s+disabled|must\s+be\s+enabled|is\s+required)|this\s+(?:site|page|app)\s+requires\s+javascript",
    re.I,
)
NOSCRIPT_CONTENT_TAGS = frozenset({"a", "img", "li", "ul", "ol", "table", "tr", "td", "article", "section", "dl", "figure", "picture"})
BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "caption", "dd", "details", "dialog",
        "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3",
        "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "summary", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
    }
)
HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
STRIKE_TAGS = frozenset({"del", "s", "strike"})

NOISE_COOKIE_RE = re.compile(
    r"(cookie|consent|gdpr|onetrust|privacy[-_]?banner|cc[-_]?banner|cybot|didomi|trustarc|modal[-_]?backdrop|newsletter[-_]?popup)",
    re.I,
)
NOISE_RELATED_RE = re.compile(
    r"(recommend|related|similar|also[-_]?bought|also[-_]?viewed|upsell|cross[-_]?sell|carousel|sponsored|advert|ad[-_]?slot|promo[-_]?grid|recently[-_]?viewed|you[-_]?may[-_]?like|customers[-_]?also|other[-_]?products|bestseller|more[-_]?items)",
    re.I,
)
NOISE_NAV_RE = re.compile(
    r"(^nav$|navbar|navigation|topbar|top[-_]?menu|main[-_]?menu|megamenu|breadcrumb|site[-_]?header|site[-_]?footer|footer|sidebar|rail|masthead)",
    re.I,
)
STRIKE_CLASS_RE = re.compile(
    r"(strike|line[-_]?through|old[-_]?price|was[-_]?price|list[-_]?price|orig(?:inal)?[-_]?price|compare[-_]?at|regular[-_]?price|rrp|msrp|price[-_]?before|crossed)",
    re.I,
)
HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)

INTERESTING_ATTRS = frozenset(
    {
        "href", "src", "data-src", "srcset", "poster", "alt", "title", "content", "datetime",
        "type", "action", "method", "name", "placeholder", "value", "itemprop", "aria-label",
        "width", "height", "preload", "controls", "autoplay", "loop", "muted", "rel", "target", "lang",
        "data-sku", "data-product-sku", "data-product-id", "data-productid", "data-itemid",
        "data-item-id", "data-asin", "data-ean", "data-gtin", "data-mpn", "data-price",
        "data-final-price", "data-availability", "data-stock", "data-id", "data-code",
        "data-model", "data-part-number",
    }
)
BOOL_HTML_ATTRS = frozenset({"controls", "autoplay", "loop", "muted"})

SCRIPT_KV_KEYS = (
    "sku", "skuid", "sku_id", "productsku", "product_sku", "productid", "product_id",
    "itemid", "item_id", "offerid", "offer_id", "asin", "gtin", "gtin13", "gtin12",
    "gtin14", "gtin8", "ean", "ean13", "upc", "isbn", "isbn13", "mpn", "partnumber",
    "part_number", "catalognumber", "dynx_itemid", "ecomm_prodid", "article_id",
    "price", "saleprice", "sale_price", "currentprice", "current_price", "finalprice",
    "final_price", "offerprice", "offer_price", "sellingprice", "selling_price",
    "priceamount", "price_amount", "lowprice", "unitprice", "unit_price",
    "availability", "stockstatus", "stock_status", "instock", "in_stock",
    "isinstock", "is_in_stock", "outofstock", "out_of_stock", "isavailable",
    "is_available", "available", "soldout", "sold_out", "inventorystatus",
    "currency", "pricecurrency", "price_currency", "brand", "name", "title",
)
SCRIPT_KV_RE = re.compile(
    r"""["']?(""" + "|".join(SCRIPT_KV_KEYS) + r""")["']?\s*[:=]\s*(?:"([^"\\\r\n]{1,120})"|'([^'\\\r\n]{1,120})'|(-?\d+(?:[.,]\d+)?|true|false|null)\b)""",
    re.I,
)
TRACKING_TOKEN_RE = re.compile(r"^\d{15,}$")  # Long numeric request/session tokens


def norm_ws(text: str) -> str:
    return " ".join(html_lib.unescape(text).replace("\xa0", " ").split())


def _safe_urljoin(base: str, rel: str) -> str:
    if not base:
        return rel
    try:
        return urljoin(base, rel)
    except ValueError:
        return rel


def _is_noscript_js_warning(node: DOMNode) -> bool:
    """Return True if a <noscript> tag contains ONLY a boilerplate JS-disabled warning (no links/lists/images/tables)."""
    if node.tag != "noscript":
        return False
    # Check if any descendant is a real content element (a, img, li, ul, table, etc.)
    stack = list(node.children)
    while stack:
        cur = stack.pop()
        if cur.tag in NOSCRIPT_CONTENT_TAGS:
            return False
        stack.extend(cur.children)
    # No rich children: skip if short boilerplate JS warning
    txt = norm_ws(" ".join(t for _, t in node.texts))
    if not txt:
        # Check plain text inside simple p/div children
        parts = []
        q = list(node.children)
        while q:
            c = q.pop(0)
            parts.extend(t for _, t in c.texts)
            q.extend(c.children)
        txt = norm_ws(" ".join(parts))
    return (not txt) or (len(txt) <= 220 and bool(NOSCRIPT_JS_WARN_RE.search(txt)))


def _primary_class_token(cls_str: str) -> str:
    """Pick first clean semantic CSS class token (ignoring dynamic/numeric utility classes)."""
    for tok in cls_str.split():
        t = tok.strip()
        if not t or len(t) > 36:
            continue
        if re.fullmatch(r"[0-9_-]+", t):
            continue
        return t
    return ""


@dataclass(eq=False)
class DOMNode:
    tag: str
    attrs: dict[str, str]
    parent: DOMNode | None = None
    children: list[DOMNode] = field(default_factory=list)
    texts: list[tuple[int, str]] = field(default_factory=list)  # (child_idx_before_which_text_appeared, raw_text)
    node_id: int = 0
    child_index: int = 1  # 1-based among same-tag siblings
    depth: int = 0
    noise_tags: frozenset[str] = field(default_factory=frozenset)
    is_strike: bool = False
    is_hidden: bool = False
    struct_path: str = ""
    class_path: str = ""
    xpath: str = ""

    def own_direct_text(self) -> str:
        return norm_ws(" ".join(t for _, t in self.texts))

    def full_text(self) -> str:
        if self.tag in SKIP_TEXT_TAGS or _is_noscript_js_warning(self):
            return ""
        parts: list[str] = []
        # Interleave texts and children in original order
        t_by_pos: dict[int, list[str]] = defaultdict(list)
        for pos, txt in self.texts:
            t_by_pos[pos].append(txt)
        for i, ch in enumerate(self.children):
            for txt in t_by_pos.get(i, ()):
                parts.append(txt)
            if ch.tag not in SKIP_TEXT_TAGS and not _is_noscript_js_warning(ch):
                if ch.tag in BLOCK_TAGS or ch.tag == "br":
                    parts.append(" ")
                parts.append(ch.full_text())
                if ch.tag in BLOCK_TAGS or ch.tag == "br":
                    parts.append(" ")
        for pos, txts in sorted(t_by_pos.items()):
            if pos >= len(self.children):
                parts.extend(txts)
        return norm_ws("".join(parts))

    def raw_script_text(self) -> str:
        return "".join(t for _, t in self.texts)


class _DOMBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.root = DOMNode(tag="document", attrs={}, depth=0)
        self.stack: list[DOMNode] = [self.root]
        self.counter = 0

    def _current(self) -> DOMNode:
        return self.stack[-1]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_dict = {k.lower(): (v if v is not None else "") for k, v in attrs if k}
        parent = self._current()
        # Count same-tag siblings for 1-based XPath index
        sib_idx = sum(1 for c in parent.children if c.tag == tag) + 1
        self.counter += 1

        cls_id = f"{attr_dict.get('id', '')} {attr_dict.get('class', '')} {attr_dict.get('role', '')} {attr_dict.get('aria-label', '')}"
        style = attr_dict.get("style", "")
        noise = set(parent.noise_tags)
        if NOISE_COOKIE_RE.search(cls_id):
            noise.add("cookie")
        if NOISE_RELATED_RE.search(cls_id):
            noise.add("related")
        if tag == "nav" or (tag in ("header", "footer", "aside") and parent.depth <= 6) or NOISE_NAV_RE.search(cls_id):
            if tag == "footer":
                noise.add("footer")
            elif tag == "nav" or NOISE_NAV_RE.search(cls_id):
                noise.add("nav")

        is_strike = parent.is_strike or (tag in STRIKE_TAGS) or bool(STRIKE_CLASS_RE.search(cls_id)) or ("line-through" in style.lower())
        is_hidden = parent.is_hidden or ("hidden" in attr_dict) or bool(HIDDEN_STYLE_RE.search(style))

        c_tok = _primary_class_token(attr_dict.get("class", ""))
        if tag in ("td", "th"):
            c_seg = f"{tag}[{sib_idx}]" + (f".{c_tok}" if c_tok else "")
        else:
            c_seg = f"{tag}.{c_tok}" if c_tok else tag

        node = DOMNode(
            tag=tag,
            attrs=attr_dict,
            parent=parent,
            node_id=self.counter,
            child_index=sib_idx,
            depth=parent.depth + 1,
            noise_tags=frozenset(noise),
            is_strike=is_strike,
            is_hidden=is_hidden,
            struct_path=f"{parent.struct_path}/{tag}" if parent.struct_path else f"/{tag}",
            class_path=f"{parent.class_path}/{c_seg}" if parent.class_path else f"/{c_seg}",
            xpath=f"{parent.xpath}/{tag}[{sib_idx}]" if parent.xpath else f"/{tag}[{sib_idx}]",
        )
        parent.children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        self.handle_starttag(tag_l, attrs)
        if tag_l not in VOID_TAGS and len(self.stack) > 1 and self.stack[-1].tag == tag_l:
            self.stack.pop()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in VOID_TAGS:
            return
        # Pop up to matching tag within reasonable depth to tolerate malformed HTML
        for i in range(len(self.stack) - 1, max(0, len(self.stack) - 12), -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def _append_text(self, chunk: str) -> None:
        if not chunk:
            return
        cur = self._current()
        pos = len(cur.children)
        if cur.texts and cur.texts[-1][0] == pos:
            cur.texts[-1] = (pos, cur.texts[-1][1] + chunk)
        else:
            cur.texts.append((pos, chunk))

    def handle_data(self, data: str) -> None:
        self._append_text(data)

    def handle_entityref(self, name: str) -> None:
        self._append_text(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._append_text(f"&#{name};")


# ---------------------------------------------------------------------------
# Candidate & Block Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TextCandidate:
    cid: str  # e.g. "N0", "N1", ...
    text: str  # whitespace-normalized verbatim DOM text
    tag: str
    block_id: str
    struct_path: str
    xpath: str
    label_ctx: str
    flags: tuple[str, ...] = ()
    element_text: str = ""  # parent element's combined text if node is a sub-text
    is_split_sub: bool = False  # True if stripped after "Label: "
    class_path: str = ""
    dom_tid: str = ""  # Exact WebSRC `tid` attribute when present on DOM element


@dataclass
class AttrCandidate:
    aid: str  # e.g. "A0"
    attr: str
    value: str
    resolved_url: str | None
    tag: str
    block_id: str
    xpath: str
    context: str
    class_path: str = ""
    flags: tuple[str, ...] = ()


@dataclass
class MetaCandidate:
    mid: str  # e.g. "M0"
    source: str  # "jsonld" | "meta" | "microdata" | "script" | "url" | "form"
    key: str
    value: str
    context: str = ""


@dataclass
class StructuralGroup:
    gid: str  # e.g. "G0" or "AG0"
    struct_path: str
    block_id: str
    member_cids: list[str]
    values: list[str]
    label_ctx: str
    tag: str = ""
    attr: str = ""  # empty for text groups; "href"/"src"/etc. for attribute groups
    sample_contexts: list[str] = field(default_factory=list)


@dataclass
class SemanticBlock:
    bid: str  # e.g. "B0"
    tag: str
    role_hint: str
    xpath: str
    noise_tags: tuple[str, ...]
    heading: str
    text: str
    char_len: int
    node_cids: list[str] = field(default_factory=list)
    attr_aids: list[str] = field(default_factory=list)
    is_table: bool = False
    is_repeated_list: bool = False


@dataclass
class ParsedPage:
    url: str
    base_url: str
    title: str
    canonical_url: str
    blocks: list[SemanticBlock]
    text_nodes: list[TextCandidate]
    attr_nodes: list[AttrCandidate]
    meta_nodes: list[MetaCandidate]
    groups: list[StructuralGroup]
    tables: list[dict[str, Any]]
    repeated_records: list[dict[str, Any]]
    full_visible_text: str
    attr_groups: list[StructuralGroup] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers for Structured Metadata, Script KV, URL Tokens, Labels
# ---------------------------------------------------------------------------


def _flatten_json(obj: Any, prefix: str = "", out: list[tuple[str, str]] | None = None, depth: int = 0) -> list[tuple[str, str]]:
    if out is None:
        out = []
    if depth > 6 or len(out) > 400:
        return out
    if isinstance(obj, dict):
        t = obj.get("@type")
        if isinstance(t, list):
            t = t[0] if t else ""
        p_next = f"{prefix}.{t}" if (t and isinstance(t, str) and not prefix.endswith(t)) else prefix
        for k, v in obj.items():
            if k.startswith("@") and k not in ("@type", "@id"):
                continue
            kp = f"{p_next}.{k}" if p_next else k
            _flatten_json(v, kp, out, depth + 1)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:25]):
            _flatten_json(item, f"{prefix}[{idx}]", out, depth + 1)
    elif obj is not None:
        val = norm_ws(str(obj))
        if val and len(val) <= 300:
            out.append((prefix, val))
    return out


def _extract_url_ids(url: str, canonical: str) -> list[tuple[str, str]]:
    """Extract plausible product/entity identifier tokens from canonical URL and page URL."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for src_name, u in (("canonical_url", canonical), ("page_url", url)):
        if not u:
            continue
        sp = urlsplit(u)
        segs = [s for s in sp.path.split("/") if s]
        for i, seg in enumerate(segs):
            # Clean trailing .html / .htm / .php
            clean = re.sub(r"\.(html?|php|aspx?|jsp)$", "", seg, flags=re.I)
            # Amazon ASIN (/dp/B07FW264WL) or numeric/alphanumeric SKU-like segments
            candidates = [clean]
            # Also split on '-' or '_' and check trailing ID token (e.g. "item-name-140212369" or "p-123456")
            if "-" in clean or "_" in clean:
                toks = re.split(r"[-_]", clean)
                if toks:
                    candidates.append(toks[-1])
                    if len(toks) >= 2 and re.fullmatch(r"[A-Za-z]{1,3}\d{3,}", toks[-1]):
                        candidates.append(toks[-1])
            for cand in candidates:
                if not cand or cand in seen or len(cand) < 3 or len(cand) > 40:
                    continue
                if TRACKING_TOKEN_RE.match(cand):
                    continue
                # Must contain at least one digit to look like an ID/SKU (avoids words like "product", "overview")
                if re.search(r"\d", cand) and re.fullmatch(r"[A-Za-z0-9._/-]+", cand):
                    seen.add(cand)
                    out.append((f"{src_name}.path[{i}]", cand))
        # Query params (lower priority; ignore obvious tracking params)
        qs = parse_qs(sp.query)
        bad_q = {"utm_source", "utm_medium", "utm_campaign", "gclid", "fbclid", "show-uid", "ref", "sid", "session", "token"}
        for qk, qvs in qs.items():
            if qk.lower() in bad_q:
                continue
            for qv in qvs[:2]:
                if qv and qv not in seen and 3 <= len(qv) <= 32 and re.search(r"\d", qv) and not TRACKING_TOKEN_RE.match(qv):
                    seen.add(qv)
                    out.append((f"{src_name}.query.{qk}", qv))
    return out


def _build_table_context_map(all_nodes: list[DOMNode]) -> tuple[dict[int, str], list[tuple[DOMNode, list[str], list[list[str]]]]]:
    """Precompute 2D (Table Title, Row Header, Col Header, Adjacent KV Key) coordinates for every table cell.

    Handles:
      - Standard <thead>/<th> tables AND legacy <tr><td><b>Header</b></td></tr> tables (WebSRC/SWDE)
      - 2-row stacked colspan headers (e.g. 'Shooting' spanning 'FG%', '3P%') & rowspan propagation
      - Both entity-row data matrices (Row 0 = 'Celtics', Col 3 = 'Q2') AND 4/6-column KV spec grids
        (| Weight | 185 g | Battery | 5000 mAh | -> Col 3 gets kv_label=Battery)
    """
    node_table_ctx: dict[int, str] = {}
    parsed_tables: list[tuple[DOMNode, list[str], list[list[str]]]] = []

    def _collect_trs(cur: DOMNode, out: list[tuple[DOMNode, bool]]) -> None:
        for ch in cur.children:
            if ch.tag == "tr":
                out.append((ch, cur.tag == "thead"))
            elif ch.tag in ("thead", "tbody", "tfoot"):
                _collect_trs(ch, out)

    def _looks_like_header_row(vals: list[str], next_vals: list[str] | None) -> bool:
        non_empty = [v for v in vals if v]
        if len(non_empty) < 2:
            return False
        if any(len(v) > 55 for v in non_empty):
            return False
        # Header rows rarely consist mostly of pure numbers, while data rows often have numbers
        num_re = re.compile(r"^[$€£¥+-]?\d+(?:[.,:/-]\d+)*%?$|^\.\d+$")
        hdr_nums = sum(1 for v in non_empty if num_re.match(v))
        if hdr_nums > len(non_empty) // 3:
            return False
        if next_vals:
            nxt_non = [v for v in next_vals if v]
            nxt_nums = sum(1 for v in nxt_non if num_re.match(v))
            if nxt_nums > hdr_nums:
                return True
        return False

    def _find_table_title(tbl: DOMNode) -> str:
        for ch in tbl.children:
            if ch.tag == "caption":
                ct = ch.full_text()
                if ct:
                    return ct[:55]
        for ak in ("aria-label", "summary", "title"):
            av = norm_ws(tbl.attrs.get(ak, ""))
            if av:
                return av[:55]
        if tbl.parent is not None and tbl in tbl.parent.children:
            sibs = tbl.parent.children
            idx = sibs.index(tbl)
            for prev in reversed(sibs[max(0, idx - 2) : idx]):
                if prev.tag in HEADING_TAGS or (prev.tag in ("div", "p", "span") and len(prev.full_text()) <= 60 and prev.children and prev.children[0].tag in ("b", "strong")):
                    ht = prev.full_text()
                    if ht and len(ht) <= 60:
                        return ht[:55]
        return ""

    def _has_nested_table(cur: DOMNode) -> bool:
        for ch in cur.children:
            if ch.tag == "table" or _has_nested_table(ch):
                return True
        return False

    def _assign_descendants(cur: DOMNode, ctx_str: str) -> None:
        # Propagate cell coordinates only to inline descendants inside compact data cells (never block containers or nested tables)
        if cur.tag in ("table", "div", "section", "article", "ul", "ol", "dl", "nav", "aside", "form"):
            return
        node_table_ctx[cur.node_id] = ctx_s_local = ctx_str
        for ch in cur.children:
            _assign_descendants(ch, ctx_s_local)

    for tbl in all_nodes:
        if tbl.tag != "table":
            continue
        # Skip outer 2000s page-layout wrapper tables that contain nested data tables!
        if _has_nested_table(tbl):
            continue
        tr_entries: list[tuple[DOMNode, bool]] = []
        _collect_trs(tbl, tr_entries)
        if not tr_entries:
            continue

        tbl_title = _find_table_title(tbl)

        # Build 2D logical grid expanding colspan & rowspan
        grid_cells: list[list[tuple[DOMNode | None, str, bool]]] = []  # (cell_node, text, is_th_or_thead)
        active_rowspans: dict[int, tuple[int, DOMNode | None, str, bool]] = {}  # col -> (remaining_rows, node, txt, is_hdr)

        for tr, in_thead in tr_entries:
            raw_cells = [c for c in tr.children if c.tag in ("td", "th")]
            if not raw_cells and not active_rowspans:
                continue
            row_out: list[tuple[DOMNode | None, str, bool]] = []
            col_ptr = 0

            def _consume_spanned() -> None:
                nonlocal col_ptr
                while col_ptr in active_rowspans:
                    rem, s_node, s_txt, s_hdr = active_rowspans[col_ptr]
                    row_out.append((None, s_txt, s_hdr))
                    if rem <= 1:
                        del active_rowspans[col_ptr]
                    else:
                        active_rowspans[col_ptr] = (rem - 1, s_node, s_txt, s_hdr)
                    col_ptr += 1

            _consume_spanned()
            for c in raw_cells:
                _consume_spanned()
                try:
                    cspan = max(1, min(24, int(c.attrs.get("colspan", "1") or "1")))
                except ValueError:
                    cspan = 1
                try:
                    rspan = max(1, min(40, int(c.attrs.get("rowspan", "1") or "1")))
                except ValueError:
                    rspan = 1
                ctxt = c.full_text()
                is_h = in_thead or (c.tag == "th")
                for dc in range(cspan):
                    row_out.append((c if dc == 0 else None, ctxt, is_h))
                    if rspan > 1:
                        active_rowspans[col_ptr + dc] = (rspan - 1, c, ctxt, is_h)
                col_ptr += cspan
            _consume_spanned()
            if any(t for _, t, _ in row_out):
                grid_cells.append(row_out)

        if not grid_cells:
            continue

        max_cols = max(len(r) for r in grid_cells)
        # Pad rows to uniform width
        for r in grid_cells:
            while len(r) < max_cols:
                r.append((None, "", False))

        # Determine header row indices (up to first 2 rows)
        hdr_rows: list[int] = []
        for ri in range(min(3, len(grid_cells))):
            r = grid_cells[ri]
            non_e = [(n, t, h) for n, t, h in r if t]
            if not non_e:
                continue
            # Single spanning banner row (all columns identical text) -> treat as table title if tbl_title empty
            uniq_t = {t for _, t, _ in non_e}
            if len(uniq_t) == 1 and max_cols >= 2 and ri == 0:
                only_t = next(iter(uniq_t))
                if not tbl_title and len(only_t) <= 60:
                    tbl_title = only_t
                hdr_rows.append(ri)
                continue
            if all(h for _, _, h in non_e):
                hdr_rows.append(ri)
            elif ri == 0 and len(grid_cells) >= 2:
                vals_cur = [t for _, t, _ in r]
                vals_nxt = [t for _, t, _ in grid_cells[ri + 1]]
                if _looks_like_header_row(vals_cur, vals_nxt):
                    hdr_rows.append(ri)
            else:
                break

        col_headers: list[str] = [""] * max_cols
        if hdr_rows:
            for ci in range(max_cols):
                parts_h: list[str] = []
                for hri in hdr_rows:
                    ht = grid_cells[hri][ci][1]
                    if ht and len(ht) <= 60 and ht != tbl_title and ht not in parts_h:
                        parts_h.append(ht)
                col_headers[ci] = " > ".join(parts_h)[:70]

        rows_data: list[list[str]] = []
        hdr_set = set(hdr_rows)
        has_alpha_re = re.compile(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u4e00-\u9fff\uac00-\ud7af\u0600-\u06FF]")
        # Detect key-value spec tables (no column header row, >=2 data rows with distinct short alpha col-0 labels)
        col0_leads = [
            r[0][1].strip().lower()
            for ri, r in enumerate(grid_cells)
            if ri not in hdr_set and len(r) >= 2 and r[0][1] and len(r[0][1]) <= 65 and has_alpha_re.search(r[0][1])
        ]
        is_kv_lead_col = (not any(col_headers)) and len(set(col0_leads)) >= 2

        for ri, r in enumerate(grid_cells):
            if ri not in hdr_set:
                rows_data.append([t for _, t, _ in r])
            row_lead = r[0][1] if r and r[0][1] and len(r[0][1]) <= 65 else ""
            for ci, (c_node, c_txt, _) in enumerate(r):
                if c_node is None:
                    continue
                ctx_parts: list[str] = []
                if tbl_title:
                    ctx_parts.append(f"tbl={tbl_title[:40]}")
                if ci == 0 and is_kv_lead_col and row_lead and ri not in hdr_set:
                    ctx_parts.append(f"row_key={row_lead[:48]}")
                if ci > 0 and row_lead and row_lead != c_txt:
                    ctx_parts.append(f"row={row_lead[:48]}")
                # Multi-column KV table support: | Key1 | Val1 | Key2 | Val2 |
                if ci >= 2:
                    prev_t = r[ci - 1][1]
                    if (
                        prev_t
                        and prev_t != row_lead
                        and prev_t != c_txt
                        and len(prev_t) <= 45
                        and has_alpha_re.search(prev_t)
                        and (prev_t.endswith((":", "：")) or r[ci - 1][2] or not re.fullmatch(r"[$€£¥+-]?\d+(?:[.,/-]\d+)*%?", prev_t))
                    ):
                        ctx_parts.append(f"kv={prev_t[:40]}")
                if ci < len(col_headers) and col_headers[ci] and col_headers[ci] != c_txt:
                    ctx_parts.append(f"col={col_headers[ci][:48]}")
                if ctx_parts and len(c_txt) <= 240:
                    ctx_s = " | ".join(ctx_parts)
                    node_table_ctx[c_node.node_id] = ctx_s
                    for ch in c_node.children:
                        _assign_descendants(ch, ctx_s)

        if rows_data:
            parsed_tables.append((tbl, col_headers if any(col_headers) else [], rows_data))

    return node_table_ctx, parsed_tables


def _nearest_label(node: DOMNode, table_ctx_map: dict[int, str] | None = None) -> str:
    """Find concise nearby label context (2D table coordinates, dt, previous sibling label, class/itemprop)."""
    hints: list[str] = []
    # Check itemprop / aria-label / id / class on node or parent
    for cur in (node, node.parent):
        if cur is None:
            continue
        ip = cur.attrs.get("itemprop")
        if ip:
            hints.append(f"itemprop={ip}")
        al = cur.attrs.get("aria-label")
        if al and len(al) <= 60:
            hints.append(f"aria={norm_ws(al)}")
    if table_ctx_map and node.node_id in table_ctx_map:
        hints.append(table_ctx_map[node.node_id])
    # Definition list <dd> -> preceding <dt> (or fallback if table_ctx_map not passed)
    cur = node
    td_node = None
    while cur is not None and cur.depth > 1:
        if cur.tag in ("td", "th", "dd"):
            td_node = cur
            break
        if cur.tag in ("div", "section", "article", "table", "ul", "ol"):
            break
        cur = cur.parent
    if td_node is not None and td_node.parent is not None:
        if td_node.tag == "dd":
            sibs = td_node.parent.children
            idx = sibs.index(td_node)
            for prev in reversed(sibs[:idx]):
                if prev.tag == "dt":
                    t = prev.full_text()
                    if t:
                        hints.append(f"dt={t[:60]}")
                    break
        elif td_node.tag == "td" and not (table_ctx_map and node.node_id in table_ctx_map):
            tr = td_node.parent
            cells = [c for c in tr.children if c.tag in ("td", "th")]
            if td_node in cells:
                cidx = cells.index(td_node)
                if cidx > 0:
                    row0_txt = cells[0].full_text()
                    if row0_txt and len(row0_txt) <= 60:
                        hints.append(f"row={row0_txt}")
    # Previous sibling inline label ending with ':'
    if node.parent is not None and node in node.parent.children:
        sibs = node.parent.children
        idx = sibs.index(node)
        if idx > 0:
            pt = sibs[idx - 1].full_text()
            if pt and len(pt) <= 50 and (pt.endswith((":", "：")) or sibs[idx - 1].tag in ("label", "strong", "b", "dt", "th")):
                hints.append(f"prev={pt}")
    return " | ".join(dict.fromkeys(hints))[:150]


def parse_price_number(raw: str) -> str | None:
    """Deterministic price/number extractor supporting US/EU/CLP/PKR/RUB/GBP/JPY locales."""
    if not raw:
        return None
    s = norm_ws(raw)
    # Remove common currency symbols/codes
    # Match numeric token with optional thousands separators and decimals
    # Prefer numbers adjacent to currency or standalone
    m = re.search(r"(?:[£$€¥₹₽]|USD|EUR|GBP|CAD|AUD|RUB|CLP|PKR|CHF|SEK|NOK|PLN|BRL|MXN|INR|R\$|Rs\.?|kr|zł|руб\.?)\s*([0-9][0-9\s.,'\u202f]*[0-9]|[0-9])", s, re.I)
    if not m:
        m = re.search(r"([0-9][0-9\s.,'\u202f]*[0-9]|[0-9])\s*(?:[£$€¥₹₽]|USD|EUR|GBP|RUB|CLP|PKR|CHF|kr|zł|руб\.?|₽)", s, re.I)
    if not m:
        m = re.search(r"([+-]?[0-9][0-9\s.,'\u202f]*[0-9]|[+-]?[0-9])", s)
    if not m:
        return None
    num = m.group(1).strip().replace("\u202f", "").replace(" ", "").replace("'", "")
    if not num:
        return None
    # Distinguish decimal vs thousands separator
    if "," in num and "." in num:
        if num.rfind(",") > num.rfind("."):
            # EU: 1.234,56
            num = num.replace(".", "").replace(",", ".")
        else:
            # US: 1,234.56
            num = num.replace(",", "")
    elif "," in num:
        parts = num.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            # EU decimal: 19,99
            num = parts[0] + "." + parts[1]
        elif all(len(p) == 3 for p in parts[1:]):
            # Thousands: 23,450 or 1,234,567
            num = "".join(parts)
        else:
            num = num.replace(",", "")
    elif "." in num:
        parts = num.split(".")
        if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            # Locale thousands dot (e.g. CLP 24.990 or 1.299.000) when >=4 digits total & no 2-digit cents
            # Note: be careful with "1.250" vs "24.990" — only treat as thousands if parts[0] != "0" and integer price >= 1000
            if parts[0] != "0" and (len(parts) > 2 or int(parts[0]) >= 10):
                num = "".join(parts)
    try:
        d = Decimal(num)
        if not d.is_finite():
            return None
        # Normalize representation cleanly without scientific notation
        return format(d.normalize(), "f") if "." in num else str(d)
    except (InvalidOperation, ValueError):
        return None


# ---------------------------------------------------------------------------
# Main Multi-Channel Parser
# ---------------------------------------------------------------------------


def parse_html(raw_html: str, url: str = "") -> ParsedPage:
    """Parse HTML into structured multi-channel representation for RDM extraction."""
    builder = _DOMBuilder()
    builder.feed(raw_html)
    builder.close()
    doc = builder.root

    # Extract <title>, <base href>, <link rel="canonical">, <meta>, JSON-LD, <script>, <form> hidden inputs
    title = ""
    base_url = url
    canonical_url = ""
    meta_nodes: list[MetaCandidate] = []
    meta_seen: set[tuple[str, str]] = set()

    def add_meta(source: str, key: str, value: str, context: str = "") -> None:
        v = norm_ws(value)
        kl = key.lower()
        max_vlen = 4000 if any(tok in kl for tok in ("desc", "synopsis", "summary", "abstract", "plot")) else 300
        if not v or len(v) > max_vlen:
            return
        sig = (kl, v)
        if sig in meta_seen:
            return
        meta_seen.add(sig)
        meta_nodes.append(MetaCandidate(mid=f"M{len(meta_nodes)}", source=source, key=key, value=v, context=context))

    # Walk full DOM once for head/meta/script/microdata
    body_node: DOMNode | None = None
    all_nodes: list[DOMNode] = []

    def walk(n: DOMNode) -> None:
        nonlocal title, base_url, canonical_url, body_node
        all_nodes.append(n)
        if n.tag == "body" and body_node is None:
            body_node = n
        elif n.tag == "title" and not title:
            title = n.full_text()
        elif n.tag == "base" and n.attrs.get("href"):
            base_url = _safe_urljoin(url, n.attrs["href"]) if url else n.attrs["href"]
        elif n.tag == "link":
            rel = n.attrs.get("rel", "").lower()
            href = n.attrs.get("href", "")
            if "canonical" in rel and href:
                canonical_url = _safe_urljoin(base_url, href) if base_url else href
            if n.attrs.get("itemprop") and href:
                add_meta("microdata", f"itemprop.{n.attrs['itemprop']}", href)
        elif n.tag == "meta":
            k = n.attrs.get("property") or n.attrs.get("name") or n.attrs.get("itemprop") or ""
            v = n.attrs.get("content", "")
            if k and v:
                kl = k.lower()
                if any(
                    tok in kl
                    for tok in (
                        "price", "sku", "avail", "stock", "product", "brand", "gtin", "ean", "isbn",
                        "title", "author", "date", "time", "publish", "tag", "keyword", "desc", "og:", "twitter:", "currency",
                    )
                ):
                    add_meta("meta", k, v)
        elif n.tag == "script":
            stype = n.attrs.get("type", "").lower()
            stext = n.raw_script_text()
            if "ld+json" in stype and stext.strip():
                try:
                    parsed_ld = json.loads(stext)
                    for k, v in _flatten_json(parsed_ld, "jsonld"):
                        add_meta("jsonld", k, v)
                except Exception:
                    # Fallback regex inside malformed JSON-LD
                    for m in SCRIPT_KV_RE.finditer(stext):
                        val = m.group(2) or m.group(3) or m.group(4) or ""
                        if val and not TRACKING_TOKEN_RE.match(val):
                            add_meta("jsonld", m.group(1), val)
            elif stext and len(stext) < 600_000:
                # Extract high-signal product/entity KV pairs from inline scripts (dataLayer, __NEXT_DATA__, skuId, etc.)
                script_hits = 0
                for m in SCRIPT_KV_RE.finditer(stext):
                    key = m.group(1)
                    val = m.group(2) or m.group(3) or m.group(4) or ""
                    if not val or TRACKING_TOKEN_RE.match(val) or len(val) > 80:
                        continue
                    # Skip noisy JS keywords or URLs except schema.org availability
                    if val.startswith(("http://", "https://")) and "schema.org" not in val:
                        continue
                    if val.lower() in ("null", "undefined", "function", "object", "string", "number"):
                        continue
                    # Grab short surrounding context (~40 chars) for disambiguation
                    s0 = max(0, m.start() - 35)
                    s1 = min(len(stext), m.end() + 35)
                    ctx = norm_ws(stext[s0:s1])
                    add_meta("script", key, val, context=ctx)
                    script_hits += 1
                    if script_hits >= 60:
                        break
        elif n.tag == "input" and n.attrs.get("type", "").lower() == "hidden":
            name = n.attrs.get("name") or n.attrs.get("id") or ""
            val = n.attrs.get("value", "")
            if name and val and len(val) <= 80 and any(
                k in name.lower() for k in ("sku", "prod", "item", "price", "id", "asin", "ean", "gtin", "code", "stock")
            ):
                if not TRACKING_TOKEN_RE.match(val):
                    add_meta("form", f"input.{name}", val)
        elif n.tag in ("option", "a"):
            target_u = n.attrs.get("value", "") if n.tag == "option" else n.attrs.get("href", "")
            if target_u.startswith(("http://", "https://")) and "?" in target_u:
                qs = parse_qs(urlsplit(target_u).query)
                for qk, qvs in qs.items():
                    if any(tok in qk.lower() for tok in ("id", "sku", "prod", "item", "event", "code")):
                        for qv in qvs[:1]:
                            if qv and 3 <= len(qv) <= 32 and re.search(r"\d", qv) and not TRACKING_TOKEN_RE.match(qv):
                                add_meta("form", f"{n.tag}.url.{qk}", qv, context=n.full_text()[:40])
        # Microdata itemprop on any element
        ip = n.attrs.get("itemprop")
        if ip and n.tag not in ("meta", "link"):
            val = n.attrs.get("content") or n.attrs.get("href") or n.attrs.get("datetime") or n.full_text()
            if val and len(val) <= 200:
                add_meta("microdata", f"itemprop.{ip}", val)

        for ch in n.children:
            walk(ch)

    walk(doc)

    # URL & canonical URL IDs
    for uk, uv in _extract_url_ids(url, canonical_url):
        add_meta("url", uk, uv)

    root_el = body_node if body_node is not None else doc

    # -----------------------------------------------------------------------
    # Partition body into Semantic Blocks (B0..Bk) for RDM Level-1 pruning
    # -----------------------------------------------------------------------
    blocks: list[SemanticBlock] = []
    node_to_block: dict[int, str] = {}

    def _assign_block(n: DOMNode, bid: str) -> None:
        node_to_block[n.node_id] = bid
        for ch in n.children:
            _assign_block(ch, bid)

    def _collect_blocks(n: DOMNode, target_chars: int = 1600) -> None:
        if n.tag in SKIP_TEXT_TAGS or _is_noscript_js_warning(n):
            return
        txt = n.full_text()
        has_media_child = n.tag in ("video", "audio", "picture", "figure", "source")
        if not txt and not has_media_child:
            return
        is_landmark = n.tag in ("main", "article", "section", "nav", "aside", "footer", "header", "table", "form", "pre")
        # Stop splitting if compact enough, leaf-ish, or table/pre/media
        if n.tag in ("table", "pre", "video", "audio", "picture") or len(txt) <= target_chars or not n.children or n.depth >= 12:
            bid = f"B{len(blocks)}"
            _assign_block(n, bid)
            # Find first heading inside block
            hd = ""
            q = [n]
            while q:
                x = q.pop(0)
                if x.tag in HEADING_TAGS:
                    hd = x.full_text()[:100]
                    break
                q.extend(x.children)
            role_hint = " ".join(
                p
                for p in (
                    n.attrs.get("role", ""),
                    n.attrs.get("id", "")[:30],
                    " ".join(n.attrs.get("class", "").split()[:3])[:50],
                )
                if p
            )
            blocks.append(
                SemanticBlock(
                    bid=bid,
                    tag=n.tag,
                    role_hint=role_hint,
                    xpath=n.xpath,
                    noise_tags=tuple(sorted(n.noise_tags)),
                    heading=hd,
                    text=txt,
                    char_len=len(txt),
                    is_table=(n.tag == "table"),
                )
            )
            return

        # Otherwise split into child blocks, grouping any loose direct text
        direct = n.own_direct_text()
        if direct:
            bid = f"B{len(blocks)}"
            node_to_block[n.node_id] = bid
            blocks.append(
                SemanticBlock(
                    bid=bid,
                    tag=n.tag,
                    role_hint=n.attrs.get("class", "")[:40],
                    xpath=n.xpath,
                    noise_tags=tuple(sorted(n.noise_tags)),
                    heading="",
                    text=direct,
                    char_len=len(direct),
                )
            )
        for ch in n.children:
            _collect_blocks(ch, target_chars=target_chars)

    _collect_blocks(root_el)
    if not blocks:
        blocks.append(
            SemanticBlock(
                bid="B0",
                tag=root_el.tag,
                role_hint="root",
                xpath=root_el.xpath or "/body",
                noise_tags=(),
                heading=title[:100],
                text=root_el.full_text(),
                char_len=len(root_el.full_text()),
            )
        )
        _assign_block(root_el, "B0")

    block_by_id = {b.bid: b for b in blocks}
    table_ctx_map, pre_parsed_tables = _build_table_context_map(all_nodes)

    # -----------------------------------------------------------------------
    # Extract Text Nodes (N0..Nm) & Attribute Nodes (A0..Ak)
    # -----------------------------------------------------------------------
    text_nodes: list[TextCandidate] = []
    attr_nodes: list[AttrCandidate] = []
    seen_attr: set[tuple[str, str, str]] = set()

    LABEL_SPLIT_RE = re.compile(
        r"^([A-Za-z\u00C0-\u024F\u0400-\u04FF][A-Za-z0-9\u00C0-\u024F\u0400-\u04FF /.#()_\-]{1,34}"
        r"|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff]{1,14})\s*[:：]\s+(.+)$"
    )

    def extract_nodes(n: DOMNode) -> None:
        if n.tag in SKIP_TEXT_TAGS or _is_noscript_js_warning(n):
            return
        bid = node_to_block.get(n.node_id, blocks[0].bid)
        lbl = _nearest_label(n, table_ctx_map)

        # Build node flags once so both text & attribute nodes carry identical noise/semantic metadata
        flags_list: list[str] = list(n.noise_tags)
        if n.is_strike:
            flags_list.append("strike")
        if n.is_hidden:
            flags_list.append("hidden")
        if n.tag in HEADING_TAGS:
            flags_list.append("heading")
        if n.tag in ("button", "a"):
            flags_list.append(n.tag)
        if n.tag in ("td", "th"):
            flags_list.append("cell")
        if n.tag == "li":
            flags_list.append("list_item")
        flags_t = tuple(dict.fromkeys(flags_list))

        # 1. Attributes on this element
        for ak, av in n.attrs.items():
            if ak in INTERESTING_ATTRS or ak.startswith("data-"):
                av_clean = norm_ws(av) if av else ("true" if ak in BOOL_HTML_ATTRS else "")
                if not av_clean or len(av_clean) > 400:
                    continue
                # Avoid flooding attr_nodes with generic width/height/name/rel on random layout divs/spans
                if ak in ("width", "height", "preload", "controls", "autoplay", "loop", "muted") and n.tag not in ("video", "audio", "source", "img", "iframe", "canvas"):
                    continue
                if ak in ("method", "name", "placeholder", "value") and n.tag not in ("form", "input", "textarea", "select", "button", "option", "meta"):
                    continue
                if ak in ("rel", "target", "lang") and n.tag not in ("a", "link", "html"):
                    continue
                if ak in ("href", "src", "data-src", "poster", "action"):
                    if av_clean.startswith(("javascript:", "mailto:", "data:", "#")):
                        continue
                    res = _safe_urljoin(base_url, av_clean) if base_url else av_clean
                else:
                    res = None
                sig = (bid, ak, av_clean)
                if sig in seen_attr:
                    continue
                seen_attr.add(sig)
                aid = f"A{len(attr_nodes)}"
                ctx = n.full_text()[:80] or lbl
                if n.tag in ("source", "video", "audio", "img", "track", "a"):
                    extra_pairs = [
                        f"{k}={v[:80]}"
                        for k, v in n.attrs.items()
                        if k != ak and k in ("src", "href", "type", "alt", "title", "poster", "media", "rel") and v
                    ]
                    if extra_pairs:
                        ctx = (ctx + " | " if ctx else "") + " ".join(extra_pairs[:3])
                attr_nodes.append(
                    AttrCandidate(
                        aid=aid,
                        attr=ak,
                        value=av_clean,
                        resolved_url=res,
                        tag=n.tag,
                        block_id=bid,
                        xpath=f"{n.xpath}/@{ak}",
                        context=ctx,
                        class_path=f"{n.class_path}/@{ak}",
                        flags=flags_t,
                    )
                )
                block_by_id[bid].attr_aids.append(aid)

        # 2. Direct text fragments (exact DOM text-node fidelity for SWDE/Expanded-SWDE/WebSRC!)
        has_block_child = any(ch.tag in BLOCK_TAGS for ch in n.children)
        elem_full = (
            n.full_text()
            if (
                len(n.children) > 0
                and not has_block_child
                and n.tag not in ("body", "html", "main", "table", "ul", "ol")
            )
            else ""
        )
        added_texts_here: set[str] = set()
        dom_tid = n.attrs.get("tid", "")
        if not dom_tid and n.parent is not None:
            dom_tid = n.parent.attrs.get("tid", "") or (n.parent.parent.attrs.get("tid", "") if n.parent.parent else "")

        for _, raw_t in n.texts:
            t = norm_ws(raw_t)
            if not t:
                continue
            cid = f"N{len(text_nodes)}"
            text_nodes.append(
                TextCandidate(
                    cid=cid,
                    text=t,
                    tag=n.tag,
                    block_id=bid,
                    struct_path=n.struct_path,
                    xpath=n.xpath,
                    label_ctx=lbl,
                    flags=flags_t,
                    element_text=elem_full if (elem_full and elem_full != t and len(elem_full) <= 4000) else "",
                    class_path=n.class_path,
                    dom_tid=dom_tid,
                )
            )
            block_by_id[bid].node_cids.append(cid)
            added_texts_here.add(t)

            # Optional prefix-split sub-candidate for "Phone: 651-641-8278" style nodes
            ms = LABEL_SPLIT_RE.match(t)
            if ms and len(ms.group(2)) >= 1:
                sub_val = ms.group(2).strip()
                if sub_val not in added_texts_here:
                    scid = f"N{len(text_nodes)}"
                    sub_lbl = f"prefix={ms.group(1)}" + (f" | {lbl}" if lbl else "")
                    text_nodes.append(
                        TextCandidate(
                            cid=scid,
                            text=sub_val,
                            tag=n.tag,
                            block_id=bid,
                            struct_path=f"{n.struct_path}#val",
                            xpath=n.xpath,
                            label_ctx=sub_lbl[:120],
                            flags=flags_t,
                            is_split_sub=True,
                            class_path=f"{n.class_path}#val",
                            dom_tid=dom_tid,
                        )
                    )
                    block_by_id[bid].node_cids.append(scid)
                    added_texts_here.add(sub_val)

        # Also add combined leaf-element text if element wraps inline formatting
        # (e.g. <span>$<b>19</b>.99</span>, <p>long synopsis with <a>links</a></p>, <div><span>date</span><span>(ago)</span></div>)
        if (
            elem_full
            and len(elem_full) <= 4000
            and elem_full not in added_texts_here
            and not has_block_child
            and n.children
        ):
            cid = f"N{len(text_nodes)}"
            text_nodes.append(
                TextCandidate(
                    cid=cid,
                    text=elem_full,
                    tag=n.tag,
                    block_id=bid,
                    struct_path=f"{n.struct_path}#elem",
                    xpath=n.xpath,
                    label_ctx=lbl,
                    flags=flags_t + ("combined_elem",),
                    class_path=f"{n.class_path}#elem",
                    dom_tid=dom_tid,
                )
            )
            block_by_id[bid].node_cids.append(cid)

        for ch in n.children:
            extract_nodes(ch)

    extract_nodes(root_el)

    # -----------------------------------------------------------------------
    # Structural Path Groups (Text G0..Gk + Attribute URL/Image AG0..AGk)
    # Combines:
    #   (1) Same-parent local clusters (multi-author, multi-tag, multi-genre, <ul><li> lists)
    #   (2) Page-global repeating card/list/column templates across blocks (LiveWeb-IE / Expanded-SWDE)
    #       with strict Key-Value table safeguard so distinct spec rows NEVER merge!
    # -----------------------------------------------------------------------
    def _group_container_key(tn: TextCandidate) -> str:
        xp = tn.xpath
        parts = [p for p in xp.split("/") if p]
        if not parts:
            return tn.struct_path
        if len(parts) >= 2 and parts[-1].startswith("li["):
            return "/".join(parts[:-1]) + "/li"
        if len(parts) >= 3 and parts[-2].startswith("li["):
            return "/".join(parts[:-2]) + "/li/" + re.sub(r"\[\d+\]$", "", parts[-1])
        return "/".join(parts[:-1]) + "/" + re.sub(r"\[\d+\]$", "", parts[-1])

    _UI_CHROME_TABS: frozenset[str] = frozenset({
        "home", "overview", "summary", "std equipment", "standard equipment", "equipment",
        "profile", "stats", "statistics", "splits", "game log", "schedule", "roster", "standings", "scoreboard",
        "photos", "pictures", "videos", "multimedia", "reviews", "user reviews", "compare", "colors",
        "pricing", "quotes", "price quote request", "get financing", "financing", "find inventory", "inventory",
        "dealer locator", "dealer sign-up", "admission", "admissions", "cost & financial aid", "financial aid",
        "academics", "academics & support", "campus life", "student life", "athletics",
        "about", "about us", "contact", "contact us", "privacy", "privacy policy", "privacy statement",
        "privacy & security", "terms", "terms of use", "terms of service", "terms & conditions",
        "site index", "sitemap", "site map", "help", "faq", "advertise", "print", "print page",
        "email", "email page", "share", "login", "sign in", "register", "my account",
    })

    _GENERIC_KV_COL_HDRS: frozenset[str] = frozenset({
        "col=value", "col=values", "col=details", "col=detail", "col=info",
        "col=information", "col=specification", "col=specifications", "col=spec", "col=specs",
    })
    _TR_CELL_RE = re.compile(r"^(.*?/tr\[\d+\])/(td\[\d+\]|th\[\d+\])")

    def _table_cell_coords(xp: str) -> tuple[str, str]:
        mm = _TR_CELL_RE.match(xp)
        if mm:
            return mm.group(1), f"{mm.group(1)}/{mm.group(2)}"
        return "", ""

    def _is_kv_spec_cluster(members: list[TextCandidate]) -> bool:
        """Detect heterogeneous 2-column key-value spec tables/dls or horizontal single-row multi-column strips,
        while preserving pure single-column vertical slices (`col=...`) across >=2 data rows in relational tables."""
        tr_xps: set[str] = set()
        cell_xps: set[str] = set()
        col_lbls: list[str] = []
        row_lbls: list[str] = []
        has_kv_marker = False
        for m in members:
            tr_x, c_x = _table_cell_coords(m.xpath)
            if tr_x:
                tr_xps.add(tr_x)
                cell_xps.add(c_x)
            for part in m.label_ctx.split(" | "):
                pl = part.lower().strip()
                if pl.startswith("col="):
                    col_lbls.append(pl)
                elif pl.startswith(("kv=", "dt=", "row_key=", "row_label=", "prev=")):
                    has_kv_marker = True
                    row_lbls.append(pl)
                elif pl.startswith("row="):
                    row_lbls.append(pl)
                    if pl.endswith((":", "：")):
                        has_kv_marker = True
        # 1. Single `<tr>` spanning >=2 distinct `<td>`/`<th>` columns (e.g. Ht | Wt | Born | College | Draft) is ALWAYS heterogeneous!
        if len(tr_xps) == 1 and len(cell_xps) >= 2:
            return True
        # 2. Mixing >=2 distinct column headers is ALWAYS heterogeneous!
        uniq_cols = set(col_lbls)
        if len(uniq_cols) >= 2:
            return True
        # 3. Pure single-column vertical slice across >=2 rows in a column-headed relational table (no KV markers): ALLOW!
        if (
            len(uniq_cols) == 1
            and len(col_lbls) == len(members)
            and len(tr_xps) >= 2
            and not has_kv_marker
            and next(iter(uniq_cols)) not in _GENERIC_KV_COL_HDRS
        ):
            return False
        if len(set(row_lbls)) >= 2:
            return True
        return False

    def _clean_group_label_ctx(members: list[TextCandidate]) -> str:
        """For vertical table-column groups, strip row-0's specific `row=...` so `col=...` describes the whole column."""
        first_ctx = members[0].label_ctx
        if "col=" not in first_ctx:
            return first_ctx
        tr_xps = {_table_cell_coords(m.xpath)[0] for m in members if _table_cell_coords(m.xpath)[0]}
        if len(tr_xps) >= 2:
            kept = [p for p in first_ctx.split(" | ") if not p.startswith("row=")]
            if kept:
                return " | ".join(kept)
        return first_ctx

    def _is_chrome_nav_group(members: list[TextCandidate], vals: list[str]) -> bool:
        """Detect pre-HTML5 `<a>`/`<li>` navigation tab bars, footer link bars, and `Home > ...` breadcrumbs."""
        if not members or not vals:
            return False
        if not all(m.tag in ("a", "li", "span", "td") for m in members):
            return False
        cleaned = [re.sub(r"^[»›>•|/\-:\s]+|[»›>|/\s]+$", "", v).strip().lower() for v in vals]
        # Breadcrumb trail starting with `Home` across anchor links (e.g. ['Home', 'Nissan', 'Versa'])
        if cleaned[0] in ("home", "main page") and len(vals) <= 8 and any(m.tag == "a" for m in members):
            return True
        if len(vals) >= 3 and any(m.tag == "a" for m in members):
            chrome_hits = sum(1 for c in cleaned if c in _UI_CHROME_TABS)
            if chrome_hits >= 2 and (chrome_hits / len(vals)) >= 0.50:
                return True
        return False

    groups: list[StructuralGroup] = []
    seen_group_vals: set[tuple[str, ...]] = set()

    # Pass A: Page-global repeating class_path groups (handles 10..246-item listing/table/card pages!)
    global_text_buckets: dict[str, list[TextCandidate]] = defaultdict(list)
    for tn in text_nodes:
        if tn.is_split_sub or tn.tag == "option":
            continue
        if "nav" in tn.flags or "cookie" in tn.flags or "footer" in tn.flags:
            continue
        if not tn.text or (len(tn.text) == 1 and not tn.text.isalnum()):
            continue
        if tn.text.rstrip().endswith((":", "：")) and len(tn.text) <= 32:
            continue
        # Only use direct leaf nodes or combined_elem (kept separate via #elem suffix in class_path)
        if tn.class_path:
            col_tag = next((p.lower().strip() for p in tn.label_ctx.split(" | ") if p.lower().strip().startswith("col=")), "")
            bkey = f"{tn.class_path}##{col_tag}" if col_tag else tn.class_path
            global_text_buckets[bkey].append(tn)

    for cpath, members in global_text_buckets.items():
        if len(members) < 2:
            continue
        if _is_kv_spec_cluster(members):
            continue
        vals = list(dict.fromkeys(m.text for m in members))
        if len(vals) < 2 or _is_chrome_nav_group(members, vals):
            continue
        sig = tuple(vals)
        if sig in seen_group_vals:
            continue
        seen_group_vals.add(sig)
        groups.append(
            StructuralGroup(
                gid=f"G{len(groups)}",
                struct_path=cpath.split("##", 1)[0],
                block_id=members[0].block_id,
                member_cids=[m.cid for m in members],
                values=vals,
                label_ctx=_clean_group_label_ctx(members),
                tag=members[0].tag,
            )
        )

    # Pass B: Local same-parent container clusters (catches multi-value siblings inside 1 container even if class differs)
    local_text_buckets: dict[tuple[str, str, str], list[TextCandidate]] = defaultdict(list)
    for tn in text_nodes:
        if not tn.is_split_sub and "combined_elem" not in tn.flags and tn.tag != "option":
            if "nav" in tn.flags or "cookie" in tn.flags or "footer" in tn.flags:
                continue
            if not tn.text or (len(tn.text) == 1 and not tn.text.isalnum()):
                continue
            if tn.text.rstrip().endswith((":", "：")) and len(tn.text) <= 32:
                continue
            gkey = _group_container_key(tn)
            lbl_key = tn.label_ctx.lower()[:32]
            local_text_buckets[(tn.block_id, gkey, lbl_key)].append(tn)
    for (bid, gkey, _), members in local_text_buckets.items():
        if len(members) < 2 or _is_kv_spec_cluster(members):
            continue
        vals = list(dict.fromkeys(m.text for m in members))
        if len(vals) < 2 or _is_chrome_nav_group(members, vals):
            continue
        sig = tuple(vals)
        if sig in seen_group_vals:
            continue
        seen_group_vals.add(sig)
        groups.append(
            StructuralGroup(
                gid=f"G{len(groups)}",
                struct_path=gkey,
                block_id=bid,
                member_cids=[m.cid for m in members],
                values=vals,
                label_ctx=_clean_group_label_ctx(members),
                tag=members[0].tag,
            )
        )

    # Pass C: Page-global & local Attribute Structural Groups (AG0..AGk for @href/@src/@data-src URL/Image arrays!)
    attr_groups: list[StructuralGroup] = []
    seen_ag_vals: set[tuple[str, ...]] = set()
    url_attrs = ("href", "src", "data-src", "poster")
    global_attr_buckets: dict[str, list[AttrCandidate]] = defaultdict(list)
    local_attr_buckets: dict[tuple[str, str, str], list[AttrCandidate]] = defaultdict(list)

    for an in attr_nodes:
        if an.attr not in url_attrs:
            continue
        if "nav" in an.flags or "cookie" in an.flags or "footer" in an.flags:
            continue
        if an.class_path:
            global_attr_buckets[an.class_path].append(an)
        # Same-parent local bucket (e.g. 6 author profile links inside <div class="authors">)
        xp_no_attr = an.xpath.rsplit("/@", 1)[0]
        parent_xp = xp_no_attr.rsplit("/", 1)[0] if "/" in xp_no_attr else ""
        if parent_xp:
            local_attr_buckets[(parent_xp, an.tag, an.attr)].append(an)

    def _emit_attr_group(path_key: str, members: list[AttrCandidate]) -> None:
        raw_vals = list(dict.fromkeys(m.value for m in members if m.value))
        res_vals = list(dict.fromkeys((m.resolved_url or m.value) for m in members if (m.resolved_url or m.value)))
        ctxs = [m.context[:50] for m in members[:4] if m.context]
        variants: list[tuple[str, list[str]]] = []
        if len(raw_vals) >= 2:
            variants.append(("raw", raw_vals))
        if len(res_vals) >= 2 and res_vals != raw_vals:
            variants.append(("full", res_vals))
        for mode_lbl, vals in variants:
            sig = tuple(vals)
            if sig in seen_ag_vals:
                continue
            seen_ag_vals.add(sig)
            attr_groups.append(
                StructuralGroup(
                    gid=f"AG{len(attr_groups)}",
                    struct_path=f"{path_key}#{mode_lbl}",
                    block_id=members[0].block_id,
                    member_cids=[m.aid for m in members],
                    values=vals,
                    label_ctx=ctxs[0] if ctxs else "",
                    tag=members[0].tag,
                    attr=f"{mode_lbl} @{members[0].attr}",
                    sample_contexts=ctxs,
                )
            )

    for cpath, members in global_attr_buckets.items():
        if len(members) >= 2:
            _emit_attr_group(cpath, members)
    for (pxp, tag, attr), members in local_attr_buckets.items():
        if len(members) >= 2:
            _emit_attr_group(f"{pxp}/{tag}/@{attr}", members)

    # -----------------------------------------------------------------------
    # Extract HTML Tables (preserving exact 2D colspan/rowspan & header binding)
    # -----------------------------------------------------------------------
    tables: list[dict[str, Any]] = [
        {
            "tid": f"T{idx_t}",
            "block_id": node_to_block.get(tbl_node.node_id, blocks[0].bid),
            "xpath": tbl_node.xpath,
            "headers": hdrs,
            "rows": rdata,
        }
        for idx_t, (tbl_node, hdrs, rdata) in enumerate(pre_parsed_tables)
    ]

    # -----------------------------------------------------------------------
    # Detect Repeated Card/List Record Containers (e.g., product cards, quotes)
    # -----------------------------------------------------------------------
    repeated_records: list[dict[str, Any]] = []
    for n in all_nodes:
        if n.tag in SKIP_TEXT_TAGS or len(n.children) < 3:
            continue
        # Group direct children by (tag, first-class-token)
        sig_groups: dict[tuple[str, str], list[DOMNode]] = defaultdict(list)
        for ch in n.children:
            if ch.tag in ("li", "article", "div", "tr"):
                cls_toks = ch.attrs.get("class", "").split()
                c0 = cls_toks[0] if cls_toks else ""
                sig_groups[(ch.tag, c0)].append(ch)
        for (ctag, c0), items in sig_groups.items():
            if len(items) >= 3:
                sample_texts = [it.full_text() for it in items]
                non_empty = [t for t in sample_texts if t]
                if len(non_empty) >= 3 and sum(len(t) for t in non_empty) / len(non_empty) >= 12:
                    repeated_records.append(
                        {
                            "rid": f"R{len(repeated_records)}",
                            "parent_xpath": n.xpath,
                            "block_id": node_to_block.get(n.node_id, blocks[0].bid),
                            "item_tag": ctag,
                            "item_class": c0,
                            "count": len(items),
                            "items": [
                                {
                                    "index": idx,
                                    "xpath": it.xpath,
                                    "text": it.full_text()[:400],
                                    "links": [
                                        _safe_urljoin(base_url, a.attrs["href"]) if base_url else a.attrs["href"]
                                        for a in _descendants_by_tag(it, "a")
                                        if a.attrs.get("href") and not a.attrs["href"].startswith(("javascript:", "#"))
                                    ][:5],
                                }
                                for idx, it in enumerate(items[:100])
                            ],
                        }
                    )

    return ParsedPage(
        url=url,
        base_url=base_url,
        title=title,
        canonical_url=canonical_url,
        blocks=blocks,
        text_nodes=text_nodes,
        attr_nodes=attr_nodes,
        meta_nodes=meta_nodes,
        groups=groups,
        tables=tables,
        repeated_records=repeated_records,
        full_visible_text=root_el.full_text(),
        attr_groups=attr_groups,
    )


def _descendants_by_tag(node: DOMNode, tag: str) -> list[DOMNode]:
    out: list[DOMNode] = []
    q = list(node.children)
    while q:
        cur = q.pop(0)
        if cur.tag == tag:
            out.append(cur)
        q.extend(cur.children)
    return out
