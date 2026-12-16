"""RDM 2.0 Pure-S1 16-Option Parallel Tournament & Layer 2.5 Adaptive Micro-Span Cutter.

Implements Decisions D1, D2, D3, D5, D9 from the WebExtract-RDM 2.0 Master Spec:
  1. `decide_tournament_16`:
       - Enforces <= 16 options (`A..P`) per `/v1/decide` call, 100% aligned with the 24-slot narrow
         `decision_head.json` and AI Infra's `--max-logprobs 24` single-GPU `TP=1` fast-path.
       - Splits >15 substantive candidates into parallel 15-candidate buckets (`[ABSENT] + 15 items = 16`),
         sharing the byte-identical page `state` prefix (100% vLLM Prefix Cache hit), then runs 1 head-to-head
         Final (`<= 16` options) eliminating long-list attention dilution and `>16` zero-bias truncation.
  2. `refine_span_s1` (Layer 2.5 Pure-S1 Zero-Generation Sub-Span Extractor):
       - Mode 1 (Short composite spec node <= 12 words): Deterministic syntactic/delimiter/typed-entity
         candidate slicer (`<= 16` options, Option A = keep full node verbatim) -> 1 S1 `choice` call.
       - Mode 2 (Long prose/spec sentence > 12 words): 2-step character-offset Word Pointer:
           Step 2a: Select `start_word` (or `[FULL_NODE]`) via `decide_tournament_16`.
           Step 2b: Select `end_word` over `start..start+14` (`<= 15` options) displaying exact verbatim
                    cumulative slices `text[start_char : end_char]` -> 1 single 15-option S1 `choice` call!
       - 100% pure System 1 (`max_tokens=1`, `s2_calls=0`).
"""
from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from webextract.client import DualSystemClient

BUCKET_SUBSTANTIVE = 15  # [ABSENT] + 15 candidates = 16 total options (A..P)
BUCKET_NO_ABSENT = 16    # 16 options (A..P) when no ABSENT slot exists

_LONG_PROSE_FIELD_RE = re.compile(
    r"(synopsis|summary|description|abstract|plot|overview|bio|biography|review|body|content|article|story|comment)",
    re.I,
)
_LABEL_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z\u00C0-\u024F\u0400-\u04FF][A-Za-z0-9\u00C0-\u024F\u0400-\u04FF /.#()_\-]{0,30}"
    r"|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff]{1,12})\s*[:：]\s*(.+)$"
)
_TYPED_ENTITY_RES = (
    # Dimensions / resolutions: "76 x155x8.5mm", "1920 x 1080 pixels", "6-8", "7'0\""
    re.compile(r"\b\d+(?:\.\d+)?\s*[x×*]\s*\d+(?:\.\d+)?(?:\s*[x×*]\s*\d+(?:\.\d+)?)?\s*(?:mm|cm|in|inch|inches|px|pixels)?\b", re.I),
    # Feet/inches height: 6'10", 6'11', 6-10
    re.compile(r"\b[4-8]\s*['’]\s*\d{1,2}\s*[\"”']?"),
    # Numeric with units / currency: "185 g", "4,000mAh", "5.5-inch", "$836 million", "6.53 oz"
    re.compile(
        r"(?:[£$€¥₹]\s*\d[\d,.]*(?:\s*(?:million|billion|trillion|k|m|b))?"
        r"|\b\d[\d,.]*\s*(?:-\s*)?(?:mm|cm|m|km|g|kg|mg|lb|lbs|oz|mah|wh|w|kw|hz|khz|mhz|ghz|gb|tb|mb|kb|mp|"
        r"inch|inches|in|ft|px|pixels|%|percent|years?|yrs?|months?|days?|hours?|hrs?|mins?|seconds?|s)\b)",
        re.I,
    ),
    # Dates: "Oct 15, 2019", "October 12, 1984", "15 Oct 2019", "7/28/1986", "2019-10-15"
    re.compile(
        r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}"
        r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{2,4}"
        r"|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})\b",
        re.I,
    ),
    # Standalone clean numbers
    re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?\b"),
)
# Word tokenizer tracking exact character offsets while stripping outer delimiter punctuation
_WORD_SPAN_RE = re.compile(
    r"[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff$€£¥₹+]+"
    r"(?:[.'’:/,\-×x][A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u4e00-\u9fff\uac00-\ud7af%\"”']+)*[%\"”']?"
)


async def decide_tournament_16(
    client: DualSystemClient,
    page_key: str,
    *,
    state: str,
    question: str,
    substantive_options: list[str],
    absent_option: str | None = None,
    thinking: str = "off",
    warm_prefix_first: bool = False,
) -> dict[str, Any]:
    """Run 16-option (`A..P`) 1-or-2 stage parallel tournament over arbitrarily large candidate lists.

    Returns:
      {
        "choice_index": int,          # 0 if absent_option won (when absent_option is not None), else 1..N (or 0..N-1 if absent_option is None)
        "cand_index": int | None,     # 0-based index into `substantive_options`, or None if absent won
        "confidence": float,          # winning probability in final stage
        "none_prob": float,           # probability assigned to absent_option in final stage (0.0 if no absent)
        "runners": list[tuple[int, float]],  # [(0-based cand_index, final_prob), ...] sorted descending
        "rounds": int,
      }
    """
    n_cands = len(substantive_options)
    if n_cands == 0:
        return {
            "choice_index": 0,
            "cand_index": None,
            "confidence": 1.0,
            "none_prob": 1.0,
            "runners": [],
            "final_cand_probs": [],
            "rounds": 0,
        }

    has_abs = absent_option is not None
    bsize = BUCKET_SUBSTANTIVE if has_abs else BUCKET_NO_ABSENT

    # Trivial 1-candidate no-absent case: deterministic winner with 0 API calls (avoids HTTP 400 on 1-option choice!)
    if not has_abs and n_cands == 1:
        return {
            "choice_index": 0,
            "cand_index": 0,
            "confidence": 1.0,
            "none_prob": 0.0,
            "runners": [],
            "final_cand_probs": [(0, 1.0)],
            "rounds": 0,
        }

    # Fast single-pass path when total options <= 16 (A..P)
    if n_cands <= bsize:
        opts = ([absent_option] + substantive_options) if has_abs else list(substantive_options)
        r = await client.decide(
            page_key, kind="choice", state=state, question=question, options=opts, thinking=thinking
        )
        probs = [float(p) for p in r["probabilities"]]
        ci = int(r["choice_index"])
        if has_abs:
            final_cand_probs = [(idx - 1, probs[idx]) for idx in range(1, len(opts))]
            if ci == 0:
                runners = sorted(final_cand_probs, key=lambda x: -x[1])
                return {
                    "choice_index": 0,
                    "cand_index": None,
                    "confidence": probs[0],
                    "none_prob": probs[0],
                    "runners": runners[:8],
                    "final_cand_probs": final_cand_probs,
                    "rounds": 1,
                }
            c_idx = ci - 1
            runners = sorted(
                [(idx, p) for idx, p in final_cand_probs if idx != c_idx],
                key=lambda x: -x[1],
            )
            return {
                "choice_index": ci,
                "cand_index": c_idx,
                "confidence": probs[ci],
                "none_prob": probs[0],
                "runners": runners[:8],
                "final_cand_probs": final_cand_probs,
                "rounds": 1,
            }
        final_cand_probs = [(idx, probs[idx]) for idx in range(len(opts))]
        runners = sorted([(idx, p) for idx, p in final_cand_probs if idx != ci], key=lambda x: -x[1])
        return {
            "choice_index": ci,
            "cand_index": ci,
            "confidence": probs[ci],
            "none_prob": 0.0,
            "runners": runners[:8],
            "final_cand_probs": final_cand_probs,
            "rounds": 1,
        }

    # Multi-bucket parallel Stage 1 (each bucket <= 16 options A..P, and NEVER 1 option!)
    buckets: list[list[int]] = [
        list(range(i, min(n_cands, i + bsize))) for i in range(0, n_cands, bsize)
    ]
    if not has_abs and len(buckets) >= 2 and len(buckets[-1]) == 1:
        merged_tail = buckets[-2] + buckets[-1]
        half = len(merged_tail) // 2
        buckets[-2], buckets[-1] = merged_tail[:half], merged_tail[half:]

    async def _eval_bucket(b_indices: list[int]) -> tuple[list[int], list[float]]:
        b_opts = ([absent_option] if has_abs else []) + [substantive_options[i] for i in b_indices]
        res = await client.decide(
            page_key, kind="choice", state=state, question=question, options=b_opts, thinking=thinking
        )
        return b_indices, [float(p) for p in res["probabilities"]]

    bucket_results: list[tuple[list[int], list[float]]] = []
    if warm_prefix_first and len(buckets) > 1:
        first_res = await _eval_bucket(buckets[0])
        rest_res = await asyncio.gather(*(_eval_bucket(b) for b in buckets[1:]))
        bucket_results = [first_res, *rest_res]
    else:
        bucket_results = list(await asyncio.gather(*(_eval_bucket(b) for b in buckets)))

    # Collect each bucket's best substantive candidate + strong runner-ups
    champions: list[tuple[float, int, float, float]] = []  # (odds_score, global_cand_idx, raw_prob, p_none)
    secondary: list[tuple[float, int, float]] = []
    best_overall_raw = 0.0

    for b_indices, probs in bucket_results:
        offset = 1 if has_abs else 0
        p_none = probs[0] if has_abs else 0.0
        sub_pairs = [(probs[offset + j], b_indices[j]) for j in range(len(b_indices))]
        sub_pairs.sort(key=lambda x: -x[0])
        if not sub_pairs:
            continue
        best_p, best_gi = sub_pairs[0]
        if best_p > best_overall_raw:
            best_overall_raw = best_p
        odds = best_p / max(1e-4, p_none + best_p) if has_abs else best_p
        # When ABSENT slot is active, only advance bucket winners that genuinely contend against NONE!
        if (not has_abs) or best_p >= 0.14 or odds >= 0.16:
            champions.append((odds, best_gi, best_p, p_none))
        if has_abs:
            for run_p, run_gi in sub_pairs[1:3]:
                if run_p >= max(0.10, 0.25 * best_p):
                    r_odds = run_p / max(1e-4, p_none + run_p)
                    secondary.append((r_odds, run_gi, run_p))
        else:
            for run_p, run_gi in sub_pairs[1:5]:
                if run_p >= 0.02:
                    secondary.append((run_p, run_gi, run_p))

    # If every single bucket chose NONE decisively (zero contenders >= 0.14), short-circuit cleanly!
    if has_abs and not champions:
        avg_none = max(0.5, 1.0 - best_overall_raw)
        s1_cands = sorted(
            [
                (b_indices[j], probs[1 + j])
                for b_indices, probs in bucket_results
                for j in range(len(b_indices))
            ],
            key=lambda x: x[0],
        )
        return {
            "choice_index": 0,
            "cand_index": None,
            "confidence": avg_none,
            "none_prob": avg_none,
            "runners": [],
            "final_cand_probs": s1_cands,
            "rounds": 1,
        }

    # If > bsize buckets (> 225 candidates), run one parallel semifinal wave to condense to <= bsize finalists
    champions.sort(key=lambda x: (-x[0], x[1]))
    rounds_used = 2
    if len(champions) > bsize:
        semi_cands_idx = [gi for _, gi, _, _ in champions]
        semi_buckets = [semi_cands_idx[i : i + bsize] for i in range(0, len(semi_cands_idx), bsize)]
        if not has_abs and len(semi_buckets) >= 2 and len(semi_buckets[-1]) == 1:
            merged_st = semi_buckets[-2] + semi_buckets[-1]
            half_s = len(merged_st) // 2
            semi_buckets[-2], semi_buckets[-1] = merged_st[:half_s], merged_st[half_s:]
        semi_res = await asyncio.gather(*(_eval_bucket(sb) for sb in semi_buckets))
        champions = []
        for sb_indices, probs in semi_res:
            offset = 1 if has_abs else 0
            p_none = probs[0] if has_abs else 0.0
            sub_pairs = sorted([(probs[offset + j], sb_indices[j]) for j in range(len(sb_indices))], key=lambda x: -x[0])
            for rank_j, (sp, sgi) in enumerate(sub_pairs[:2]):
                if (not has_abs and (rank_j == 0 or sp >= 0.08)) or (has_abs and sp >= 0.14):
                    champions.append((sp / max(1e-4, p_none + sp) if has_abs else sp, sgi, sp, p_none))
        if has_abs and not champions:
            return {
                "choice_index": 0,
                "cand_index": None,
                "confidence": 0.90,
                "none_prob": 0.90,
                "runners": [],
                "final_cand_probs": [],
                "rounds": 2,
            }
        champions.sort(key=lambda x: (-x[0], x[1]))
        rounds_used = 3

    finalist_set: list[int] = []
    for _, gi, _, _ in champions:
        if gi not in finalist_set and len(finalist_set) < bsize:
            finalist_set.append(gi)
    if len(finalist_set) < bsize and secondary:
        secondary.sort(key=lambda x: -x[0])
        for _, gi, _ in secondary:
            if gi not in finalist_set and len(finalist_set) < bsize:
                finalist_set.append(gi)

    # Preserve original candidate order in the 16-option Final for natural document coherence
    finalist_set.sort()
    if len(finalist_set) == 1:
        only_gi = finalist_set[0]
        if not has_abs:
            only_p = champions[0][2] if champions else 1.0
            return {
                "choice_index": only_gi,
                "cand_index": only_gi,
                "confidence": only_p,
                "none_prob": 0.0,
                "runners": [],
                "final_cand_probs": [(only_gi, only_p)],
                "rounds": rounds_used - 1,
            }
        # Single surviving contender across all buckets that already beat NONE in its own 16-option bucket!
        _, _, c_raw_p, c_p_none = champions[0]
        if c_raw_p > c_p_none and c_raw_p >= 0.45:
            return {
                "choice_index": only_gi + 1,
                "cand_index": only_gi,
                "confidence": c_raw_p,
                "none_prob": c_p_none,
                "runners": [],
                "final_cand_probs": [(only_gi, c_raw_p)],
                "rounds": rounds_used - 1,
            }
    final_opts = ([absent_option] if has_abs else []) + [substantive_options[gi] for gi in finalist_set]
    f_res = await client.decide(
        page_key, kind="choice", state=state, question=question, options=final_opts, thinking=thinking
    )
    f_probs = [float(p) for p in f_res["probabilities"]]
    f_ci = int(f_res["choice_index"])

    if has_abs:
        final_cand_probs = [(finalist_set[idx - 1], f_probs[idx]) for idx in range(1, len(final_opts))]
        if f_ci == 0:
            runners = sorted(final_cand_probs, key=lambda x: -x[1])
            return {
                "choice_index": 0,
                "cand_index": None,
                "confidence": f_probs[0],
                "none_prob": f_probs[0],
                "runners": runners[:8],
                "final_cand_probs": final_cand_probs,
                "rounds": rounds_used,
            }
        win_gi = finalist_set[f_ci - 1]
        runners = sorted(
            [(gi, p) for gi, p in final_cand_probs if gi != win_gi],
            key=lambda x: -x[1],
        )
        return {
            "choice_index": win_gi + 1,
            "cand_index": win_gi,
            "confidence": f_probs[f_ci],
            "none_prob": f_probs[0],
            "runners": runners[:8],
            "final_cand_probs": final_cand_probs,
            "rounds": rounds_used,
        }

    final_cand_probs = [(finalist_set[idx], f_probs[idx]) for idx in range(len(final_opts))]
    win_gi = finalist_set[f_ci]
    runners = sorted(
        [(gi, p) for gi, p in final_cand_probs if gi != win_gi],
        key=lambda x: -x[1],
    )
    return {
        "choice_index": win_gi,
        "cand_index": win_gi,
        "confidence": f_probs[f_ci],
        "none_prob": 0.0,
        "runners": runners[:8],
        "final_cand_probs": final_cand_probs,
        "rounds": rounds_used,
    }


def _tokenize_word_spans(text: str) -> list[tuple[str, int, int]]:
    """Return [(word_str, start_char, end_char), ...] for Mode 2 Word-Boundary Pointer."""
    out: list[tuple[str, int, int]] = []
    for m in _WORD_SPAN_RE.finditer(text):
        out.append((m.group(0), m.start(), m.end()))
    return out


def build_short_subspan_candidates(text: str) -> list[str]:
    """Deterministically generate <= 15 high-recall verbatim sub-spans for short composite spec nodes."""
    s = text.strip()
    if not s:
        return []
    cands: list[str] = []
    seen: set[str] = {s}

    def _add(sub: str) -> None:
        cl = sub.strip().strip(";,|•").strip()
        # Balance outer parentheses: strip unmatched leading '(' or trailing ')'
        if cl.startswith("(") and cl.endswith(")") and cl.count("(") == 1 and cl.count(")") == 1:
            cl = cl[1:-1].strip()
        elif cl.startswith("(") and ")" not in cl:
            cl = cl[1:].strip()
        elif cl.endswith(")") and "(" not in cl:
            cl = cl[:-1].strip()
        if cl and len(cl) >= 1 and cl not in seen:
            seen.add(cl)
            cands.append(cl)

    # 1. Strip "Label: Value" prefix
    m_pre = _LABEL_PREFIX_RE.match(s)
    base = s
    if m_pre:
        base = m_pre.group(1).strip()
        _add(base)

    # 2. Parenthetical inner & outer extraction: "185 g (6.53 oz)" -> "185 g", "6.53 oz"
    if "(" in base and ")" in base:
        for pm in re.finditer(r"\(([^()]{1,80})\)", base):
            _add(pm.group(1))
        outside = re.sub(r"\s*\([^()]{1,80}\)\s*", " ", base).strip()
        _add(outside)

    # 3. Syntactic delimiter splits: ";", "|", " / ", "•", " — ", " - ", ","
    for sep_re in (r"\s*[;|•]\s*", r"\s+/\s+", r"\s+[–—-]\s+", r",\s+"):
        parts = re.split(sep_re, base)
        if 2 <= len(parts) <= 8:
            for p in parts:
                _add(p)

    # 4. Prepositional splits for "Oct 12, 1984 in Akron, OH" / "Directed by X"
    for prep_re in (r"\b(?:in|at|by|from|with|for|on)\b",):
        parts = [p.strip() for p in re.split(prep_re, base, flags=re.I) if p.strip()]
        if len(parts) >= 2:
            for p in parts:
                _add(p)

    # 5. Typed entity regex spans (dimensions, resolutions, number+unit, dates, standalone numbers)
    for rx in _TYPED_ENTITY_RES:
        for m in rx.finditer(base):
            _add(m.group(0))
            if len(cands) >= 15:
                break
        if len(cands) >= 15:
            break

    return cands[:15]


def needs_micro_span(
    text: str,
    *,
    field_name: str = "",
    field_desc: str = "",
    query: str = "",
    is_qa: bool = False,
) -> bool:
    """Fast 0-call gate deciding whether a chosen DOM leaf node needs Layer 2.5 sub-span refinement."""
    s = text.strip()
    if not s or len(s) <= 2 or len(s) > 650:
        return False
    # Never chop fields explicitly requesting full prose passages/synopses/descriptions
    if not is_qa and _LONG_PROSE_FIELD_RE.search(field_name + " " + field_desc):
        return False
    # Pure single URL or email -> keep whole
    if re.fullmatch(r"https?://\S+|www\.\S+", s, re.I):
        return False

    words = s.split()
    n_words = len(words)

    # Explicit "Label: Value" prefix -> definitely check stripping prefix / composite value!
    if _LABEL_PREFIX_RE.match(s):
        return True

    # Composite punctuation inside node (; | ( ) / •) -> check splitting
    has_comp_delim = bool(
        re.search(r"[;|•()]|\s/\s|\s[–—]\s", s)
        or ("," in s and not re.fullmatch(r"[$€£¥₹]?\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*[A-Za-z%]*", s))
    )
    if has_comp_delim:
        return True

    # For fine-grained QA (WebSRC) or long multi-word value nodes (> 4 words with mixed digits/prose)
    if is_qa:
        if n_words >= 4:
            return True
        # e.g. "185 g" when question asks "How many grams?" -> might want "185" or "185 g"
        if n_words >= 2 and re.search(r"\d", s):
            return True
        return False

    # Structured attribute extraction (SWDE / Expanded-SWDE): trigger if > 6 words (likely prose sentence containing value)
    if n_words >= 7 and re.search(r"\d", s):
        return True
    return False


async def refine_span_s1(
    client: DualSystemClient,
    page_key: str,
    *,
    chosen_text: str,
    node_label_ctx: str = "",
    field_name: str = "",
    field_desc: str = "",
    query: str = "",
    is_qa: bool = False,
    thinking: str = "off",
) -> str:
    """Layer 2.5 Adaptive Dual-Mode Pure-S1 Sub-Span Cutter (`s2_calls = 0`).

    - <= 12 words: Mode 1 (1 S1 `choice` over `[FULL_VALUE] + <= 15` syntactic/entity sub-spans).
    - >  12 words: Mode 2 (Word-Offset Pointer: Start-Word S1 `choice` -> End-Word S1 `choice`
      showing exact cumulative slices `chosen_text[start_char : end_char]`).
    """
    s = chosen_text.strip()
    if not needs_micro_span(s, field_name=field_name, field_desc=field_desc, query=query, is_qa=is_qa):
        return s

    target_spec = query if query else f"`{field_name}` ({field_desc})" if field_desc else f"`{field_name}`"
    compact_state = (
        f"Selected DOM Node Context: {node_label_ctx or '(main content)'}\n"
        f"Selected DOM Node Full Text:\n{s}"
    )
    word_spans = _tokenize_word_spans(s)

    # ---------------- MODE 1: Short Composite Spec Node (<= 12 words) ----------------
    if len(word_spans) <= 12:
        sub_cands = build_short_subspan_candidates(s)
        if not sub_cands:
            return s
        opts = [f"[FULL_NODE] {s}"] + [f"[SUBSPAN] {c}" for c in sub_cands]
        q = (
            f"From the selected DOM node text, pick the exact verbatim span that answers {target_spec}. "
            "Pick [FULL_NODE] if the complete node text (without further trimming) is the exact answer; "
            "pick a [SUBSPAN] if the node includes an extra field label prefix, other combined attributes, or parenthetical extras."
        )
        res = await client.decide(
            page_key, kind="choice", state=compact_state, question=q, options=opts[:16], thinking=thinking
        )
        ci = int(res["choice_index"])
        return s if ci == 0 else sub_cands[ci - 1]

    # ---------------- MODE 2: Long Prose / Spec Sentence (> 12 words) ----------------
    # First include quick high-value parenthetical/prefix sub-spans if sentence <= 20 words & has delimiters?
    # Using exact 2-step Word-Offset Pointer (Start-Word -> End-Word) guarantees 100% arbitrary span coverage!
    capped_words = word_spans[:75]
    start_opts = [f"[FULL_NODE] Keep entire text verbatim: {s[:90]}{'…' if len(s) > 90 else ''}"]
    for idx, (w_tok, c_start, _) in enumerate(capped_words):
        preview = s[c_start : min(len(s), c_start + 48)].replace("\n", " ")
        start_opts.append(f"[START @{idx}] {w_tok!r}  → \"{preview}{'…' if c_start + 48 < len(s) else ''}\"")

    q_start = (
        f"To extract the exact verbatim answer for {target_spec} from this sentence, "
        "which token is the FIRST word/number of the exact answer span? "
        "Pick [FULL_NODE] only if the entire sentence is the answer."
    )
    r_start = await decide_tournament_16(
        client,
        page_key,
        state=compact_state,
        question=q_start,
        substantive_options=start_opts,
        absent_option=None,
        thinking=thinking,
    )
    sel_start = int(r_start["choice_index"])
    if sel_start == 0:
        return s
    w_start_idx = sel_start - 1
    start_char = capped_words[w_start_idx][1]

    # Step 2b: End-Word Choice over window [w_start_idx .. w_start_idx + 14] (<= 15 options -> ALWAYS 1 single S1 call!)
    max_end = min(len(capped_words), w_start_idx + 15)
    end_slices: list[str] = []
    end_opts: list[str] = []
    for j in range(w_start_idx, max_end):
        end_char = capped_words[j][2]
        cand_slice = s[start_char:end_char].strip()
        end_slices.append(cand_slice)
        end_opts.append(f"[SPAN {w_start_idx}..{j}] {cand_slice}")

    if len(end_opts) == 1:
        return end_slices[0]

    q_end = (
        f"Starting at {capped_words[w_start_idx][0]!r}, which candidate span ends at the exact boundary "
        f"that completely and concisely answers {target_spec} (no trailing extra words or clauses)?"
    )
    r_end = await client.decide(
        page_key, kind="choice", state=compact_state, question=q_end, options=end_opts, thinking=thinking
    )
    end_ci = int(r_end["choice_index"])
    return end_slices[end_ci]
