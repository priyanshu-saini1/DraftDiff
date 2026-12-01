"""Preprocessing: entity masking, header detection, ignore rules, and offset tokenization."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from draftdiff.nlp.profiles import DocumentProfile, IgnoreRules

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
PHONE_RE = re.compile(
    r"(?:(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?!\w))"
    r"|(?<!\w)\+\d{8,15}(?!\w)"
)
MONTH_NAMES = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
DATE_RE = re.compile(
    rf"\b(?:(?:{MONTH_NAMES})\.?\s+\d{{1,2}}(?:,\s*\d{{2,4}})?|"
    rf"(?:{MONTH_NAMES})\.?\s+(?:19|20)\d{{2}}|"
    rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}|"
    rf"(?:19|20)\d{{2}}\s*[-–—]\s*(?:(?:19|20)\d{{2}}|present|current))\b",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<!\w)[$€£]?\d+(?:[.,]\d+)?%?(?!\w)")

QUOTE_RE = re.compile(r'(?:"[^"\n]{20,}"|“[^”\n]{20,}”)')
REFERENCE_HEADER_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\.?\s*)?(?:references|bibliography|works\s+cited)\s*:?$",
    re.IGNORECASE,
)
KNOWN_HEADERS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "methodology",
        "methods",
        "results",
        "discussion",
        "conclusion",
        "conclusions",
        "references",
        "bibliography",
        "works cited",
        "appendix",
        "table of contents",
        "summary",
        "professional summary",
        "objective",
        "experience",
        "work experience",
        "employment history",
        "education",
        "skills",
        "technical skills",
        "core competencies",
        "projects",
        "certifications",
        "awards",
        "publications",
        "contact",
        "contact information",
    }
)
NUMBERED_HEADER_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s,&/-]{1,60}$")
MARKDOWN_HEADER_RE = re.compile(r"^#{1,6}\s+\S")
PROMPT_PREFIX_RE = re.compile(r"^(?:q(?:uestion)?\s*\d+|prompt)\s*[:.)\-]", re.IGNORECASE)
CODE_BOILERPLATE_RE = re.compile(
    r"^(?:import\s+\S+|from\s+\S+\s+import\s+.+|if\s+__name__\s*==\s*['\"]__main__['\"]\s*:)$"
)

PROSE_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’-]*")
CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|->|=>|::|[+\-*/%=<>!&|^~]+")
CODE_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
CODE_LINE_COMMENT_RE = re.compile(r"(?://|#)[^\n]*")
CODE_STRING_RE = re.compile(r'(?:"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')')

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Token:
    """Normalized lexical token anchored to exact display character offsets."""

    norm: str
    raw: str
    start: int
    end: int
    index: int


@dataclass(frozen=True)
class TextUnit:
    """Coherent semantic unit (sentence or chunk) anchored to display offsets."""

    text: str
    start: int
    end: int
    token_count: int


@dataclass(frozen=True)
class LineMeta:
    """Line-level structural classification used by preprocessing and preview UI."""

    start: int
    end: int
    is_header: bool
    is_ignored: bool


@dataclass
class PreprocessedDocument:
    """Display text alongside masked/filtered tokens and semantic units."""

    display_text: str
    cleaned_text: str
    tokens: list[Token]
    units: list[TextUnit]
    lines: list[LineMeta]
    headers_detected: int
    entities_masked: int


def is_section_header(line: str) -> bool:
    """Return True if a line is likely a structural section or resume heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 85:
        return False
    if stripped.startswith(("- ", "* ")):
        return False
    if MARKDOWN_HEADER_RE.match(stripped):
        return True
    cleaned = re.sub(r"[:\-–—]+$", "", stripped).strip().lower()
    if cleaned in KNOWN_HEADERS:
        return True
    if NUMBERED_HEADER_RE.match(stripped) and not stripped.endswith((".", "!", "?")):
        return True
    words = stripped.split()
    if (
        1 <= len(words) <= 5
        and not stripped.endswith((".", "!", "?", ",", ";"))
        and not EMAIL_RE.search(stripped)
        and (stripped.isupper() or all(w[0].isupper() for w in words if w[0].isalpha()))
    ):
        return True
    return False


def _is_question_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if stripped.endswith("?") or PROMPT_PREFIX_RE.match(stripped):
        return True
    return lower.startswith(("define ", "explain ")) and len(stripped.split()) <= 15


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _build_mask_bitmap(length: int, excluded_spans: list[tuple[int, int]]) -> bytearray:
    mask = bytearray(length)
    for start, end in excluded_spans:
        s = max(0, start)
        e = min(length, end)
        if e > s:
            mask[s:e] = b"\x01" * (e - s)
    return mask


def _is_masked(mask: bytearray, start: int, end: int) -> bool:
    return any(mask[start:end])


def _mask_entities_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pattern in (URL_RE, EMAIL_RE, PHONE_RE, DATE_RE, NUMBER_RE):
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end()))
    return spans


def _strip_entities_from_unit(text: str) -> str:
    cleaned = URL_RE.sub(" ", text)
    cleaned = EMAIL_RE.sub(" ", cleaned)
    cleaned = PHONE_RE.sub(" ", cleaned)
    cleaned = DATE_RE.sub(" ", cleaned)
    cleaned = NUMBER_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_code_excluded_spans(text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    comment_spans: list[tuple[int, int]] = []
    literal_spans: list[tuple[int, int]] = []
    for match in CODE_BLOCK_COMMENT_RE.finditer(text):
        comment_spans.append((match.start(), match.end()))
    for match in CODE_LINE_COMMENT_RE.finditer(text):
        comment_spans.append((match.start(), match.end()))
    for match in CODE_STRING_RE.finditer(text):
        literal_spans.append((match.start(), match.end()))
    for match in NUMBER_RE.finditer(text):
        literal_spans.append((match.start(), match.end()))
    return comment_spans, literal_spans


def _build_units(
    display_text: str,
    mask: bytearray,
    *,
    profile: DocumentProfile,
    mask_entities: bool,
    tokens: list[Token],
) -> list[TextUnit]:
    """Segment non-ignored text into coherent >= min_sentence_tokens semantic units."""
    if not tokens:
        return []

    if profile.code_mode:
        # Group non-comment lines into ~8-line overlapping blocks or per-function chunks
        raw_lines: list[tuple[int, int, str]] = []
        cursor = 0
        for line in display_text.split("\n"):
            end = cursor + len(line)
            if not _is_masked(mask, cursor, max(cursor + 1, end)) and line.strip():
                cleaned_line = CODE_STRING_RE.sub('"STR"', line)
                cleaned_line = CODE_LINE_COMMENT_RE.sub("", cleaned_line).strip()
                if len(cleaned_line.split()) >= 2:
                    raw_lines.append((cursor, end, cleaned_line))
            cursor = end + 1

        units: list[TextUnit] = []
        window = 5
        stride = 3
        for idx in range(0, max(1, len(raw_lines)), stride):
            slice_lines = raw_lines[idx : idx + window]
            if not slice_lines:
                break
            unit_text = "\n".join(x[2] for x in slice_lines)
            tok_count = len(CODE_TOKEN_RE.findall(unit_text))
            if tok_count >= profile.min_sentence_tokens:
                units.append(
                    TextUnit(
                        text=unit_text,
                        start=slice_lines[0][0],
                        end=slice_lines[-1][1],
                        token_count=tok_count,
                    )
                )
            if idx + window >= len(raw_lines):
                break
        return units

    # Prose / Resume unit extraction
    units = []
    cursor = 0
    for segment in SENTENCE_BOUNDARY_RE.split(display_text):
        if not segment:
            continue
        pos = display_text.find(segment, cursor)
        if pos == -1:
            continue
        end = pos + len(segment)
        cursor = end

        # Keep segment if majority of characters are unmasked
        unmasked_slice = [
            display_text[i] for i in range(pos, end) if not mask[i]
        ]
        candidate = "".join(unmasked_slice).strip()
        if mask_entities:
            candidate = _strip_entities_from_unit(candidate)
        toks = PROSE_TOKEN_RE.findall(candidate)
        if len(toks) >= profile.min_sentence_tokens:
            units.append(
                TextUnit(
                    text=candidate,
                    start=pos,
                    end=end,
                    token_count=len(toks),
                )
            )

    # Fallback chunking if a long prose document has almost no sentence boundaries
    if not units and len(tokens) >= profile.min_sentence_tokens:
        chunk_sz = max(40, profile.min_sentence_tokens * 5)
        stride = max(25, chunk_sz - 15)
        for idx in range(0, len(tokens), stride):
            slice_toks = tokens[idx : idx + chunk_sz]
            if len(slice_toks) < profile.min_sentence_tokens:
                break
            units.append(
                TextUnit(
                    text=" ".join(t.norm for t in slice_toks),
                    start=slice_toks[0].start,
                    end=slice_toks[-1].end,
                    token_count=len(slice_toks),
                )
            )
            if idx + chunk_sz >= len(tokens):
                break

    return units


def preprocess_document(
    display_text: str,
    profile: DocumentProfile,
    rules: IgnoreRules,
) -> PreprocessedDocument:
    """Preprocess document according to profile and ignore rules while keeping offsets."""
    excluded_spans: list[tuple[int, int]] = []
    line_metas: list[LineMeta] = []
    headers_detected = 0
    in_references = False

    cursor = 0
    for raw_line in display_text.split("\n"):
        end = cursor + len(raw_line)
        stripped = raw_line.strip()
        is_header = (
            bool(CODE_BOILERPLATE_RE.match(stripped))
            if profile.code_mode
            else is_section_header(raw_line)
        )
        if is_header:
            headers_detected += 1
        if rules.ignore_references and REFERENCE_HEADER_RE.match(stripped):
            in_references = True

        ignored_line = (
            (rules.ignore_headers and is_header)
            or (rules.ignore_references and in_references)
            or (rules.ignore_questions and not profile.code_mode and _is_question_line(raw_line))
        )
        if ignored_line and end > cursor:
            excluded_spans.append((cursor, end))

        line_metas.append(
            LineMeta(start=cursor, end=end, is_header=is_header, is_ignored=ignored_line)
        )
        cursor = end + 1

    if rules.ignore_quotes and not profile.code_mode:
        for match in QUOTE_RE.finditer(display_text):
            excluded_spans.append((match.start(), match.end()))

    entities_masked = 0
    if profile.code_mode:
        comment_spans, literal_spans = _extract_code_excluded_spans(display_text)
        excluded_spans.extend(comment_spans)
        excluded_spans.extend(literal_spans)
        entities_masked = len(literal_spans)
    elif rules.mask_entities:
        ent_spans = _mask_entities_spans(display_text)
        excluded_spans.extend(ent_spans)
        entities_masked = len(ent_spans)

    merged_excluded = _merge_spans(excluded_spans)
    mask = _build_mask_bitmap(len(display_text), merged_excluded)

    token_re = CODE_TOKEN_RE if profile.code_mode else PROSE_TOKEN_RE
    tokens: list[Token] = []
    for match in token_re.finditer(display_text):
        s, e = match.start(), match.end()
        if _is_masked(mask, s, e):
            continue
        raw_tok = match.group(0)
        norm_tok = raw_tok if profile.code_mode else raw_tok.lower().strip("’'")
        if not norm_tok:
            continue
        tokens.append(
            Token(norm=norm_tok, raw=raw_tok, start=s, end=e, index=len(tokens))
        )

    cleaned_text = " ".join(t.norm for t in tokens)
    units = _build_units(
        display_text,
        mask,
        profile=profile,
        mask_entities=rules.mask_entities,
        tokens=tokens,
    )

    return PreprocessedDocument(
        display_text=display_text,
        cleaned_text=cleaned_text,
        tokens=tokens,
        units=units,
        lines=line_metas,
        headers_detected=headers_detected,
        entities_masked=entities_masked,
    )


def map_span_to_line_indices(lines: list[LineMeta], char_start: int, char_end: int) -> list[int]:
    """Return line indices overlapping a display character range."""
    if not lines:
        return []
    starts = [ln.start for ln in lines]
    first = max(0, bisect.bisect_right(starts, char_start) - 1)
    hits: list[int] = []
    for idx in range(first, len(lines)):
        if lines[idx].start >= char_end:
            break
        if lines[idx].end > char_start:
            hits.append(idx)
    return hits
