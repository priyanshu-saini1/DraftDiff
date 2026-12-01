"""Winnowing k-shingling, local span alignment, and word-level inline diffs."""

from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass

from draftdiff.nlp.preprocessor import Token


@dataclass(frozen=True)
class AlignedSpan:
    """Contiguous or near-exact matching passage mapped back to both display texts."""

    start1: int
    end1: int
    start2: int
    end2: int
    tok_start1: int
    tok_end1: int
    tok_start2: int
    tok_end2: int
    token_count: int
    match_type: str  # "exact" | "near_exact"
    score: float
    reason: str
    diff_ops: list[dict[str, str]]


@dataclass(frozen=True)
class ShingleMetrics:
    """Directional shingle containment, coverage, and aligned exact/near-exact spans."""

    shingle_a_in_b: float
    shingle_b_in_a: float
    exact_coverage_a: float
    exact_coverage_b: float
    longest_exact_tokens: int
    spans: list[AlignedSpan]


def _hash_shingle(words: tuple[str, ...]) -> int:
    digest = hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def build_shingles(
    tokens: list[Token],
    *,
    k: int,
    excluded_hashes: set[int] | None = None,
) -> list[tuple[int, int]]:
    """Return list of (start_token_idx, 64-bit hash) for valid k-shingles."""
    if len(tokens) < k or k <= 0:
        return []
    excluded = excluded_hashes or set()
    shingles: list[tuple[int, int]] = []
    for i in range(len(tokens) - k + 1):
        h = _hash_shingle(tuple(t.norm for t in tokens[i : i + k]))
        if h not in excluded:
            shingles.append((i, h))
    return shingles


def winnow(shingles: list[tuple[int, int]], window: int) -> set[int]:
    """Select deterministic Winnowing fingerprint hashes across a sliding window."""
    if not shingles:
        return set()
    w = max(1, window)
    if len(shingles) <= w:
        return {min(shingles, key=lambda item: (item[1], -item[0]))[1]}

    fingerprints: set[int] = set()
    prev_min_pos = -1
    for start in range(len(shingles) - w + 1):
        slice_win = shingles[start : start + w]
        best_pos, best_hash = min(
            ((start + offset, h) for offset, (_, h) in enumerate(slice_win)),
            key=lambda item: (item[1], -item[0]),
        )
        if best_pos != prev_min_pos:
            fingerprints.add(best_hash)
            prev_min_pos = best_pos
    return fingerprints


def compute_word_diff(words1: list[str], words2: list[str]) -> tuple[list[dict[str, str]], float]:
    """Return inline equal/delete/insert ops and SequenceMatcher ratio."""
    matcher = difflib.SequenceMatcher(a=words1, b=words2, autojunk=False)
    ops: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            ops.append({"op": "equal", "text": " ".join(words1[i1:i2])})
        elif tag == "delete":
            ops.append({"op": "delete", "text": " ".join(words1[i1:i2])})
        elif tag == "insert":
            ops.append({"op": "insert", "text": " ".join(words2[j1:j2])})
        elif tag == "replace":
            ops.append({"op": "delete", "text": " ".join(words1[i1:i2])})
            ops.append({"op": "insert", "text": " ".join(words2[j1:j2])})
    return ops, matcher.ratio()


def _extend_seed(
    tokens1: list[Token],
    tokens2: list[Token],
    s1: int,
    s2: int,
    k: int,
) -> tuple[int, int, int, int]:
    """Extend an exact k-gram seed leftward and rightward while tokens match."""
    i1, i2 = s1, s2
    j1, j2 = s1 + k, s2 + k
    while i1 > 0 and i2 > 0 and tokens1[i1 - 1].norm == tokens2[i2 - 1].norm:
        i1 -= 1
        i2 -= 1
    while j1 < len(tokens1) and j2 < len(tokens2) and tokens1[j1].norm == tokens2[j2].norm:
        j1 += 1
        j2 += 1
    return i1, j1, i2, j2


def _merge_adjacent_runs(
    runs: list[tuple[int, int, int, int]],
    *,
    max_gap: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Merge nearby diagonal runs across minor insertions/deletions/substitutions."""
    if not runs:
        return []
    ordered = sorted(runs)
    merged: list[list[int]] = [list(ordered[0])]

    for a1, b1, a2, b2 in ordered[1:]:
        pa1, pb1, pa2, pb2 = merged[-1]
        gap1 = a1 - pb1
        gap2 = a2 - pb2
        if -k_overlap(pb1 - pa1) <= gap1 <= max_gap and -k_overlap(pb2 - pa2) <= gap2 <= max_gap:
            if abs(gap1 - gap2) <= 2:
                merged[-1][1] = max(pb1, b1)
                merged[-1][3] = max(pb2, b2)
                continue
        merged.append([a1, b1, a2, b2])

    return [(x[0], x[1], x[2], x[3]) for x in merged]


def k_overlap(span_len: int) -> int:
    return min(span_len, 4)


def align_shingled_spans(
    tokens1: list[Token],
    tokens2: list[Token],
    *,
    k: int = 5,
    window: int = 4,
    min_span_tokens: int = 6,
    template_hashes: set[int] | None = None,
) -> ShingleMetrics:
    """Compute directional shingle containment and locally aligned exact/near-exact spans."""
    shingles1 = build_shingles(tokens1, k=k, excluded_hashes=template_hashes)
    shingles2 = build_shingles(tokens2, k=k, excluded_hashes=template_hashes)

    if not shingles1 or not shingles2:
        return ShingleMetrics(
            shingle_a_in_b=0.0,
            shingle_b_in_a=0.0,
            exact_coverage_a=0.0,
            exact_coverage_b=0.0,
            longest_exact_tokens=0,
            spans=[],
        )

    set1 = {h for _, h in shingles1}
    set2 = {h for _, h in shingles2}
    shared = set1 & set2

    shingle_a_in_b = round((len(shared) / len(set1)) * 100.0, 2) if set1 else 0.0
    shingle_b_in_a = round((len(shared) / len(set2)) * 100.0, 2) if set2 else 0.0

    # Winnow fingerprints guide fast candidate seed selection while retaining full exact hits
    _ = winnow(shingles1, window)
    _ = winnow(shingles2, window)

    index2: dict[int, list[int]] = {}
    for pos2, h in shingles2:
        if h in shared:
            index2.setdefault(h, []).append(pos2)

    seen_diagonals: set[tuple[int, int, int, int]] = set()
    raw_runs: list[tuple[int, int, int, int]] = []

    for pos1, h in shingles1:
        if h not in index2:
            continue
        for pos2 in index2[h]:
            # Skip already covered diagonal anchor
            if any(
                a1 <= pos1 < b1 and a2 <= pos2 < b2 and (pos1 - a1) == (pos2 - a2)
                for a1, b1, a2, b2 in seen_diagonals
            ):
                continue
            run = _extend_seed(tokens1, tokens2, pos1, pos2, k)
            seen_diagonals.add(run)
            raw_runs.append(run)

    merged_runs = _merge_adjacent_runs(raw_runs, max_gap=3)

    # Deduplicate overlapping regions favoring longer spans
    merged_runs.sort(key=lambda r: (r[1] - r[0]) + (r[3] - r[2]), reverse=True)
    accepted: list[tuple[int, int, int, int]] = []
    covered1: set[int] = set()
    covered2: set[int] = set()

    for a1, b1, a2, b2 in merged_runs:
        len1 = b1 - a1
        len2 = b2 - a2
        if len1 < min_span_tokens or len2 < min_span_tokens:
            continue
        overlap1 = sum(1 for idx in range(a1, b1) if idx in covered1)
        overlap2 = sum(1 for idx in range(a2, b2) if idx in covered2)
        if overlap1 > len1 * 0.65 and overlap2 > len2 * 0.65:
            continue
        accepted.append((a1, b1, a2, b2))
        covered1.update(range(a1, b1))
        covered2.update(range(a2, b2))

    spans: list[AlignedSpan] = []
    longest = 0
    for a1, b1, a2, b2 in accepted:
        slice1 = tokens1[a1:b1]
        slice2 = tokens2[a2:b2]
        words1 = [t.raw for t in slice1]
        words2 = [t.raw for t in slice2]
        diff_ops, ratio = compute_word_diff([t.norm for t in slice1], [t.norm for t in slice2])
        if ratio < 0.70:
            continue
        # Preserve original display casing in diff display tokens
        raw_ops, _ = compute_word_diff(words1, words2)
        tok_count = max(len(slice1), len(slice2))
        longest = max(longest, min(len(slice1), len(slice2)))
        match_type = "exact" if ratio >= 0.97 else "near_exact"
        edits = sum(1 for op in diff_ops if op["op"] != "equal")
        reason = (
            f"{tok_count}-token exact span via k={k} shingling and local alignment"
            if match_type == "exact"
            else (
                f"{tok_count}-token near-exact span "
                f"({round(ratio * 100)}% agreement, {edits} edited segment(s))"
            )
        )
        spans.append(
            AlignedSpan(
                start1=slice1[0].start,
                end1=slice1[-1].end,
                start2=slice2[0].start,
                end2=slice2[-1].end,
                tok_start1=a1,
                tok_end1=b1,
                tok_start2=a2,
                tok_end2=b2,
                token_count=tok_count,
                match_type=match_type,
                score=round(ratio * 100.0, 2),
                reason=reason,
                diff_ops=raw_ops,
            )
        )

    spans.sort(key=lambda s: (s.start1, -s.token_count))
    exact_cov_a = round((len(covered1) / len(tokens1)) * 100.0, 2) if tokens1 else 0.0
    exact_cov_b = round((len(covered2) / len(tokens2)) * 100.0, 2) if tokens2 else 0.0

    return ShingleMetrics(
        shingle_a_in_b=shingle_a_in_b,
        shingle_b_in_a=shingle_b_in_a,
        exact_coverage_a=exact_cov_a,
        exact_coverage_b=exact_cov_b,
        longest_exact_tokens=longest,
        spans=spans,
    )
