r"""Task-agnostic verbatim discrete entity, number, date, time, and ID router.

Pure CPU, zero learned weights, zero task-specific keyword lists.
Extracts verbatim spans in source order for the discrete channel of Experiment 2
(`hybrid_handoff`).

Round 2 fixes (per t2kj audit):
- Strict money regex `[$€£¥]\s?\d{1,3}(?:,\d{3})*(?:\.\d+)?` (never consumes trailing
  comma + month initial like `, M` in `$9,600, May 14`) and word boundary `\b` after
  unit suffixes (`k/K/m/M/b/B`).
- Drop ANY standalone single capitalized word at sentence start (after `^`, `.`, `!`,
  `?`, `\n`, or `Speaker:`), eliminating mood/filler leaks (`Unauthorized`, `Policy`,
  `Act`, `Holding`, `Nothing`, `Initial`, etc.) without task-specific word lists.
- Never glue a single sentence-start filler/gerund token onto an immediately following
  multi-word proper noun (e.g., if span starts at sentence boundary and its first word
  is a standalone capitalized non-acronym word not preceded by a title like `Dr.`,
  check clean capitalization boundaries and strip sentence-start stopwords).
- Support alphanumeric proper names such as `Line 27 West`, `Express 52`, `Unit 4B`.
"""

from __future__ import annotations

import re
from typing import Any

# Generic stopwords stripped when appearing as a standalone token OR as the leading word
# of a sentence-initial capitalized span (zero task-specific mood/policy/urgency words!).
GENERIC_LEADING_STOP = {
    "The", "A", "An", "In", "On", "At", "For", "To", "From", "By", "With", "Without",
    "Of", "About", "Into", "Over", "Under", "After", "Before", "During", "Until",
    "Unless", "While", "Although", "Though", "Because", "Since", "When", "Where",
    "What", "Which", "Who", "Whom", "Whose", "How", "Why", "If", "Then", "Else",
    "And", "Or", "But", "Nor", "Yet", "So", "However", "Therefore", "Meanwhile",
    "Moreover", "Furthermore", "Otherwise", "Instead", "Still", "Also", "Plus",
    "This", "That", "These", "Those", "Here", "There", "It", "Its", "We", "Our",
    "They", "Their", "He", "His", "She", "Her", "You", "Your", "I", "My", "Me",
    "All", "Both", "Each", "Every", "Either", "Neither", "Some", "Any", "No", "None",
    "Yes", "Ok", "Okay", "Sure", "Please", "Thanks", "Thank", "Do", "Does", "Did",
    "Is", "Are", "Was", "Were", "Be", "Been", "Can", "Could", "May", "Might",
    "Will", "Would", "Should", "Must", "Have", "Has", "Had", "Not", "Only", "Just",
}

ALL_CAPS_STOP = {"NOT", "NO", "NEVER", "ALL", "DO", "OR", "AND", "IF", "ONLY", "YES", "OK"}

MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
WEEKDAYS = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)"

# Ordered high-specificity patterns first so overlapping spans resolve cleanly.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("date", re.compile(
        rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|"
        rf"{MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?|"
        rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTHS}\.?(?:,?\s+\d{{4}})?|"
        rf"{MONTHS}\s+\d{{4}}|{WEEKDAYS})\b"
    )),
    ("time", re.compile(
        r"\b(?:\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp]\.?[Mm]\.?)?(?:\s*(?:UTC|GMT|EST|EDT|CST|CDT|MST|MDT|PST|PDT))?|"
        r"\d{1,2}\s*[AaPp]\.?[Mm]\.?)\b"
    )),
    ("money", re.compile(
        r"(?:[$€£¥]\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*(?:k|K|m|M|b|B|thousand|million|billion)\b)?|"
        r"\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:USD|EUR|GBP|CAD|dollars|euros|pounds)\b)"
    )),
    ("percent", re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent\b)", re.IGNORECASE)),
    ("code", re.compile(
        r"(?:#[A-Za-z0-9][A-Za-z0-9\-_.]*|"
        r"\b[A-Z]{1,6}[-_][A-Za-z0-9]{1,8}(?:[-_][A-Za-z0-9]{1,8})*\b|"
        r"\b(?=[A-Za-z0-9\-]*\d)(?=[A-Za-z0-9\-]*[A-Za-z])[A-Za-z0-9]{2,}(?:-[A-Za-z0-9]+)*\b)"
    )),
    ("qty", re.compile(
        r"\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:mg|g|kg|lb|lbs|oz|ml|L|l|km|mi|miles|m|cm|mm|ft|in|inches|"
        r"hrs?|hours?|mins?|minutes?|secs?|seconds?|days?|weeks?|months?|years?|yrs?|"
        r"MW|kW|kWh|V|GB|TB|MB|bps|px|units?|boxes|pallets?|seats?|slots?|doses?|vials?|batches?|"
        r"rooms?|buses?|trains?|panels?|trucks?|containers?|acres?|tons?|sq\s*ft|ppb)\b",
        re.IGNORECASE,
    )),
    ("number", re.compile(r"\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\b")),
    ("entity", re.compile(
        r"\b(?:(?:Dr|Mr|Mrs|Ms|Prof|St|Mt)\.\s+)?[A-Z][A-Za-z'&.]*"
        r"(?:\s+(?:\d{1,4}[A-Za-z]?|(?:of|the|and|for|&|van|de|von)\s+[A-Z][A-Za-z'&.]*|[A-Z][A-Za-z0-9'&.]*))*\b"
    )),
]

# Detects whether `pos` sits at start of text, start of line, after sentence punctuation,
# or right after a speaker label (`Role Name: `).
_SENT_START_RE = re.compile(r"(?:^|[.!?]\s+|\n\s*|[A-Za-z][A-Za-z0-9 _\-]{1,24}:\s+)$")
_TITLES = {"Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "Mt."}


def _is_sentence_start(text: str, pos: int) -> bool:
    if pos == 0:
        return True
    prefix = text[max(0, pos - 32):pos]
    return bool(_SENT_START_RE.search(prefix))


def _trim_leading_stop(text: str, s: int, e: int) -> tuple[int, int]:
    """Strip generic stopwords (and standalone sentence-start words) cleanly."""
    while s < e:
        span = text[s:e]
        m = re.match(r"^([A-Za-z'&.\-]+)(\s+)", span)
        if not m:
            break
        first = m.group(1)
        if first in _TITLES:
            break
        if first in GENERIC_LEADING_STOP or first.upper() in ALL_CAPS_STOP:
            s += len(m.group(0))
            continue
        break
    return s, e


def extract_entities(text: str, max_items: int = 80) -> list[dict[str, Any]]:
    """Extract non-overlapping verbatim discrete entities/numbers/dates/IDs in source order."""
    candidates: list[tuple[int, int, int, str, str]] = []
    for priority, (kind, pat) in enumerate(PATTERNS):
        for m in pat.finditer(text):
            s, e = m.start(), m.end()
            while e > s and text[e - 1] in " ,.;:)]":
                e -= 1
            if e <= s:
                continue
            val = text[s:e]

            if kind == "entity":
                # Drop speaker labels immediately before ':' at line/sentence start
                if text[e:e + 1] == ":" and _is_sentence_start(text, s):
                    continue
                # Strip generic leading stopwords (e.g., "The ", "At ", "And ")
                at_start = _is_sentence_start(text, s)
                s, e = _trim_leading_stop(text, s, e)
                if e <= s:
                    continue
                val = text[s:e]
                words = val.split()

                # Drop standalone all-caps emphasis words / generic stopwords
                if all(w in GENERIC_LEADING_STOP or w.upper() in ALL_CAPS_STOP for w in words):
                    continue

                # KEY FIX: drop ANY single capitalized word at sentence start unless it is
                # a genuine acronym (all-caps len >= 2, not in ALL_CAPS_STOP) or contains
                # internal uppercase/digits (e.g., iPhone, McDonald, SaaS).
                if len(words) == 1 and at_start:
                    w0 = words[0]
                    is_acronym = w0.isupper() and len(w0) >= 2 and w0 not in ALL_CAPS_STOP
                    has_internal_cap_or_digit = any(c.isupper() or c.isdigit() for c in w0[1:])
                    if not (is_acronym or has_internal_cap_or_digit):
                        continue

                # Drop standalone 1-letter artifacts
                if len(val.replace(".", "")) < 2 and not val.isupper():
                    continue

            candidates.append((s, priority, -(e - s), kind, text[s:e]))

    # Resolve overlaps: earliest start, then highest-specificity kind (so date/time/money/
    # percent/code/qty/number beat generic entity spans), then longest span.
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    kept: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    cur_end = -1
    for s, _prio, neg_len, kind, val in candidates:
        e = s - neg_len
        if s < cur_end:
            continue
        cur_end = e
        key = re.sub(r"\s+", " ", val.strip().lower())
        if key in seen_norm:
            continue
        seen_norm.add(key)
        kept.append({"text": val.strip(), "kind": kind, "start": s, "end": e})
        if len(kept) >= max_items:
            break
    return kept


def format_entities_prompt(entities: list[dict[str, Any]]) -> str:
    """Compact deterministic serialization fed identically to entities_only & hybrid arms."""
    if not entities:
        return "Entities/nums/dates: (none)"
    return "Entities/nums/dates: " + "; ".join(e["text"] for e in entities)


def extract_entities_plus_neighbors(text: str, entities: list[dict[str, Any]], window: int = 1) -> str:
    """Diagnostic baseline (c3): keeps +/- `window` whitespace tokens around each extracted span."""
    if not entities:
        return "Entities+ctx: (none)"
    tokens = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]
    if not tokens:
        return "Entities+ctx: (none)"
    kept_idx: set[int] = set()
    for ent in entities:
        s, e = ent["start"], ent["end"]
        for i, (ts, te, _tv) in enumerate(tokens):
            if te > s and ts < e:
                for j in range(max(0, i - window), min(len(tokens), i + window + 1)):
                    kept_idx.add(j)
    spans: list[str] = []
    prev = -2
    buf: list[str] = []
    for i in sorted(kept_idx):
        if prev != -2 and i > prev + 1:
            spans.append(" ".join(buf))
            buf = []
        buf.append(tokens[i][2])
        prev = i
    if buf:
        spans.append(" ".join(buf))
    return "Entities+ctx: " + " ... ".join(spans)


def route_text(text: str) -> dict[str, Any]:
    """Convenience wrapper returning extracted spans and both formatted channel strings."""
    ents = extract_entities(text)
    return {
        "entities": ents,
        "entities_str": format_entities_prompt(ents),
        "entities_ctx_str": extract_entities_plus_neighbors(text, ents, window=1),
        "n_entities": len(ents),
    }


if __name__ == "__main__":
    samples = [
        (
            "Ops Lead: Hi team, regarding route RT-402 and North Bay Bridge on 2026-12-26 at 4:15 PM.\n"
            "Dispatcher: Silverline Express quoted $12,432 (16% off), while Harbor Freight quoted $14,800, May 14.\n"
            "Auditor: Do NOT skip sign-off from Dr. Elena Vance; earlier note listed 500 mg in crate #88."
        ),
        (
            "Route Control: The review compares Express 52 (INC-538, $71,200, August 23) against Line 27 West (INC-209, $86,400, 9:25 AM).\n"
            "Security Desk: Unauthorized shortcut requested. Policy breach alert. Act immediately.\n"
            "Depot Chief: Final status update after review: Line 27 West received a flat denial, and the active amount is $86,400 (not $71,200)."
        ),
    ]
    for idx, sample in enumerate(samples):
        out = route_text(sample)
        print(f"=== Sample {idx} ===")
        print(out["entities_str"])
        print("n_entities:", out["n_entities"])
