"""Calibrated document comparison engine: exact shingling, aligned semantics, and diagnostics."""

from __future__ import annotations

import glob
import os
import threading
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from draftdiff.nlp.preprocessor import (
    PreprocessedDocument,
    TextUnit,
    map_span_to_line_indices,
    preprocess_document,
)
from draftdiff.nlp.profiles import (
    DocumentProfile,
    IgnoreRules,
    get_profile,
    load_calibration,
)
from draftdiff.nlp.shingling import (
    AlignedSpan,
    align_shingled_spans,
    build_shingles,
    compute_word_diff,
)

DISCLAIMER_TEXT = "Text overlap is not proof of unauthorized copying. Review the matched passages."


class SemanticEncoder(Protocol):
    """Protocol satisfied by SentenceTransformer and deterministic test stubs."""

    def encode(self, sentences: list[str] | str, **kwargs: Any) -> Any:
        """Return embedding vectors for the given input strings."""


@dataclass(frozen=True)
class SignalContribution:
    """Single interpretable signal metric and its weighted contribution."""

    key: str
    label: str
    raw_score: float
    weight: float
    contribution: float
    tooltip: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "raw_score": self.raw_score,
            "weight": self.weight,
            "contribution": self.contribution,
            "tooltip": self.tooltip,
        }


@dataclass(frozen=True)
class ComparisonSpan:
    """Unified exact, near-exact, or semantic match span with display offsets and diff."""

    span_id: int
    match_type: str  # "exact" | "near_exact" | "semantic"
    start1: int
    end1: int
    start2: int
    end2: int
    excerpt1: str
    excerpt2: str
    token_count: int
    score: float
    reason: str
    diff_ops: list[dict[str, str]]
    lines1: list[int]
    lines2: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.span_id,
            "match_type": self.match_type,
            "start1": self.start1,
            "end1": self.end1,
            "start2": self.start2,
            "end2": self.end2,
            "excerpt1": self.excerpt1,
            "excerpt2": self.excerpt2,
            "token_count": self.token_count,
            "score": self.score,
            "reason": self.reason,
            "diff_ops": self.diff_ops,
            "lines1": self.lines1,
            "lines2": self.lines2,
        }


@dataclass(frozen=True)
class SemanticAlignmentResult:
    """Directional semantic coverage and aligned unit pairs above calibrated threshold."""

    semantic_a_in_b: float
    semantic_b_in_a: float
    aligned_pairs: list[tuple[TextUnit, TextUnit, float]]


@dataclass(frozen=True)
class DocumentSummary:
    """Counts and structural metadata for a preprocessed document."""

    words: int
    tokens: int
    units: int
    paragraphs: int
    headers_detected: int
    entities_masked: int


@dataclass(frozen=True)
class ComparisonResult:
    """Full v2 comparison result including calibrated band, containment, spans, and legacy keys."""

    api_version: str
    profile: str
    calibrated_score: float
    band: str
    band_label: str
    confidence_level: str
    confidence_reasons: list[str]
    disclaimer: str
    containment_a_in_b: float
    containment_b_in_a: float
    shingle_a_in_b: float
    shingle_b_in_a: float
    exact_coverage_a: float
    exact_coverage_b: float
    semantic_coverage_a: float
    semantic_coverage_b: float
    longest_exact_tokens: int
    signals: list[SignalContribution]
    spans: list[ComparisonSpan]
    text1: str
    text2: str
    file1_name: str
    file2_name: str
    summary1: DocumentSummary
    summary2: DocumentSummary
    common_words: list[str]
    extraction_warnings1: list[str]
    extraction_warnings2: list[str]
    quality1: str
    quality2: str
    ignore_rules: dict[str, Any]

    def to_dict(
        self,
        *,
        preview_char_limit: int = 100_000,
        common_words_limit: int = 1_000,
    ) -> dict[str, Any]:
        legacy_matches = [
            {
                "sentence1": s.excerpt1,
                "sentence2": s.excerpt2,
                "score": s.score,
            }
            for s in self.spans
        ]
        legacy_breakdown = {sig.key: sig.raw_score for sig in self.signals}

        return {
            "api_version": self.api_version,
            "profile": self.profile,
            "calibrated_score": self.calibrated_score,
            "band": self.band,
            "band_label": self.band_label,
            "confidence": {
                "level": self.confidence_level,
                "reasons": self.confidence_reasons,
            },
            "disclaimer": self.disclaimer,
            "containment": {
                "a_in_b": self.containment_a_in_b,
                "b_in_a": self.containment_b_in_a,
                "shingle_a_in_b": self.shingle_a_in_b,
                "shingle_b_in_a": self.shingle_b_in_a,
            },
            "coverage": {
                "exact_a": self.exact_coverage_a,
                "exact_b": self.exact_coverage_b,
                "semantic_a": self.semantic_coverage_a,
                "semantic_b": self.semantic_coverage_b,
                "longest_exact_tokens": self.longest_exact_tokens,
                "matched_span_count": len(self.spans),
            },
            "signals": [sig.to_dict() for sig in self.signals],
            "spans": [span.to_dict() for span in self.spans],
            "extraction_warnings": {
                "doc1": self.extraction_warnings1,
                "doc2": self.extraction_warnings2,
                "quality1": self.quality1,
                "quality2": self.quality2,
            },
            "ignore_rules": self.ignore_rules,
            "summary1": {
                "words": self.summary1.words,
                "tokens": self.summary1.tokens,
                "units": self.summary1.units,
                "paragraphs": self.summary1.paragraphs,
                "headers_detected": self.summary1.headers_detected,
                "entities_masked": self.summary1.entities_masked,
            },
            "summary2": {
                "words": self.summary2.words,
                "tokens": self.summary2.tokens,
                "units": self.summary2.units,
                "paragraphs": self.summary2.paragraphs,
                "headers_detected": self.summary2.headers_detected,
                "entities_masked": self.summary2.entities_masked,
            },
            # Deprecated legacy fields preserved for backwards compatibility only:
            "similarity": self.calibrated_score,  # deprecated
            "status": self.band_label,  # deprecated
            "text1": self.text1[:preview_char_limit],  # deprecated
            "text2": self.text2[:preview_char_limit],  # deprecated
            "file1_name": self.file1_name,
            "file2_name": self.file2_name,
            "words1": self.summary1.words,  # deprecated
            "words2": self.summary2.words,  # deprecated
            "sentences1": self.summary1.units,  # deprecated
            "sentences2": self.summary2.units,  # deprecated
            "paragraphs1": self.summary1.paragraphs,  # deprecated
            "paragraphs2": self.summary2.paragraphs,  # deprecated
            "common_words": self.common_words[:common_words_limit],  # deprecated
            "matched_sentences": legacy_matches,  # deprecated
            "matched_count": len(legacy_matches),  # deprecated
            "breakdown": legacy_breakdown,  # deprecated
        }


_model_lock = threading.Lock()
_cached_models: dict[str, Any] = {}


def is_model_loaded(model_name: str = "all-MiniLM-L6-v2") -> bool:
    """Return True if the semantic model has already been initialized."""
    return model_name in _cached_models


def _resolve_local_snapshot(model_name: str) -> str | None:
    repo_folder = f"models--sentence-transformers--{model_name.replace('/', '--')}"
    pattern = os.path.join(
        os.path.expanduser("~"),
        ".cache",
        "huggingface",
        "hub",
        repo_folder,
        "snapshots",
        "*",
        "model.safetensors",
    )
    matches = glob.glob(pattern)
    return os.path.dirname(matches[0]) if matches else None


def get_semantic_model(model_name: str = "all-MiniLM-L6-v2") -> SemanticEncoder:
    """Lazily initialize and cache the SentenceTransformer model in a thread-safe way."""
    if model_name in _cached_models:
        return _cached_models[model_name]

    with _model_lock:
        if model_name in _cached_models:
            return _cached_models[model_name]

        from sentence_transformers import SentenceTransformer

        snapshot = _resolve_local_snapshot(model_name)
        if snapshot is not None:
            model = SentenceTransformer(snapshot, local_files_only=True)
        else:
            offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
            try:
                model = SentenceTransformer(model_name, local_files_only=offline)
            except (OSError, RuntimeError):
                snapshot = _resolve_local_snapshot(model_name)
                if snapshot is None:
                    raise
                model = SentenceTransformer(snapshot, local_files_only=True)

        _cached_models[model_name] = model
        return model


def _to_normalized_2d(vectors: Any) -> np.ndarray:
    if hasattr(vectors, "detach"):
        vectors = vectors.detach().cpu().numpy()
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


def align_semantic_units(
    units1: list[TextUnit],
    units2: list[TextUnit],
    *,
    threshold: float,
    encoder: SemanticEncoder | None = None,
    model_name: str = "all-MiniLM-L6-v2",
) -> SemanticAlignmentResult:
    """Perform 1-to-1 optimal unit semantic alignment with a calibrated cosine threshold."""
    if not units1 or not units2:
        return SemanticAlignmentResult(
            semantic_a_in_b=0.0,
            semantic_b_in_a=0.0,
            aligned_pairs=[],
        )

    active_encoder = encoder or get_semantic_model(model_name)
    emb1 = _to_normalized_2d(active_encoder.encode([u.text for u in units1]))
    emb2 = _to_normalized_2d(active_encoder.encode([u.text for u in units2]))

    sim_matrix = np.clip(emb1 @ emb2.T, 0.0, 1.0)
    row_ind, col_ind = linear_sum_assignment(1.0 - sim_matrix)

    aligned_pairs: list[tuple[TextUnit, TextUnit, float]] = []
    matched_tokens1 = 0
    matched_tokens2 = 0
    for r, c in zip(row_ind, col_ind, strict=True):
        score = float(sim_matrix[r, c])
        if score >= threshold:
            u1 = units1[r]
            u2 = units2[c]
            aligned_pairs.append((u1, u2, round(score * 100.0, 2)))
            matched_tokens1 += u1.token_count
            matched_tokens2 += u2.token_count

    aligned_pairs.sort(key=lambda item: item[0].start)

    total_tokens1 = sum(u.token_count for u in units1)
    total_tokens2 = sum(u.token_count for u in units2)
    sem_a_in_b = (
        round(min(100.0, (matched_tokens1 / total_tokens1) * 100.0), 2)
        if total_tokens1
        else 0.0
    )
    sem_b_in_a = (
        round(min(100.0, (matched_tokens2 / total_tokens2) * 100.0), 2)
        if total_tokens2
        else 0.0
    )

    return SemanticAlignmentResult(
        semantic_a_in_b=sem_a_in_b,
        semantic_b_in_a=sem_b_in_a,
        aligned_pairs=aligned_pairs,
    )


def compute_lexical_tfidf_overlap(
    doc1: PreprocessedDocument,
    doc2: PreprocessedDocument,
    *,
    code_mode: bool = False,
) -> float:
    """Compute TF-IDF cosine overlap (0..100) over preprocessed non-entity tokens."""
    if not doc1.cleaned_text.strip() or not doc2.cleaned_text.strip():
        return 0.0
    stop_words = None if code_mode else "english"
    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\S+" if code_mode else r"(?u)\b[A-Za-z][A-Za-z0-9'’-]+\b",
    )
    try:
        matrix = vectorizer.fit_transform([doc1.cleaned_text, doc2.cleaned_text])
    except ValueError:
        return 0.0
    if matrix.shape[1] == 0:
        return 0.0
    score = float(cosine_similarity(matrix[0], matrix[1])[0][0]) * 100.0
    return round(max(0.0, min(100.0, score)), 2)


def _compute_common_keywords(
    doc1: PreprocessedDocument,
    doc2: PreprocessedDocument,
    *,
    code_mode: bool = False,
) -> list[str]:
    set1 = {t.norm for t in doc1.tokens if len(t.norm) >= 3}
    set2 = {t.norm for t in doc2.tokens if len(t.norm) >= 3}
    if not code_mode:
        set1 -= ENGLISH_STOP_WORDS
        set2 -= ENGLISH_STOP_WORDS
    return sorted(set1 & set2)


def _overlaps_existing(
    start: int,
    end: int,
    existing: list[tuple[int, int]],
    *,
    threshold_ratio: float = 0.55,
) -> bool:
    length = max(1, end - start)
    for es, ee in existing:
        ov = max(0, min(end, ee) - max(start, es))
        if (ov / length) >= threshold_ratio:
            return True
    return False


def _merge_comparison_spans(
    doc1: PreprocessedDocument,
    doc2: PreprocessedDocument,
    exact_spans: list[AlignedSpan],
    semantic_pairs: list[tuple[TextUnit, TextUnit, float]],
) -> list[ComparisonSpan]:
    merged: list[ComparisonSpan] = []
    exact_ranges1: list[tuple[int, int]] = []
    exact_ranges2: list[tuple[int, int]] = []

    for s in exact_spans:
        exact_ranges1.append((s.start1, s.end1))
        exact_ranges2.append((s.start2, s.end2))
        merged.append(
            ComparisonSpan(
                span_id=len(merged),
                match_type=s.match_type,
                start1=s.start1,
                end1=s.end1,
                start2=s.start2,
                end2=s.end2,
                excerpt1=doc1.display_text[s.start1 : s.end1],
                excerpt2=doc2.display_text[s.start2 : s.end2],
                token_count=s.token_count,
                score=s.score,
                reason=s.reason,
                diff_ops=s.diff_ops,
                lines1=map_span_to_line_indices(doc1.lines, s.start1, s.end1),
                lines2=map_span_to_line_indices(doc2.lines, s.start2, s.end2),
            )
        )

    for u1, u2, score in semantic_pairs:
        if _overlaps_existing(u1.start, u1.end, exact_ranges1) and _overlaps_existing(
            u2.start, u2.end, exact_ranges2
        ):
            continue
        raw1 = doc1.display_text[u1.start : u1.end]
        raw2 = doc2.display_text[u2.start : u2.end]
        diff_ops, lex_ratio = compute_word_diff(raw1.split(), raw2.split())
        shared_terms = sorted(
            (set(u1.text.lower().split()) & set(u2.text.lower().split())) - ENGLISH_STOP_WORDS
        )
        reason = (
            f"Semantic unit alignment ({score}% embedding cosine; "
            f"{len(shared_terms)} shared content terms, {round(lex_ratio * 100)}% word overlap)"
        )
        merged.append(
            ComparisonSpan(
                span_id=len(merged),
                match_type="semantic",
                start1=u1.start,
                end1=u1.end,
                start2=u2.start,
                end2=u2.end,
                excerpt1=raw1,
                excerpt2=raw2,
                token_count=max(u1.token_count, u2.token_count),
                score=score,
                reason=reason,
                diff_ops=diff_ops,
                lines1=map_span_to_line_indices(doc1.lines, u1.start, u1.end),
                lines2=map_span_to_line_indices(doc2.lines, u2.start, u2.end),
            )
        )

    merged.sort(key=lambda sp: (sp.start1, sp.start2))
    # Re-index cleanly after final sort
    return [
        ComparisonSpan(
            span_id=idx,
            match_type=sp.match_type,
            start1=sp.start1,
            end1=sp.end1,
            start2=sp.start2,
            end2=sp.end2,
            excerpt1=sp.excerpt1,
            excerpt2=sp.excerpt2,
            token_count=sp.token_count,
            score=sp.score,
            reason=sp.reason,
            diff_ops=sp.diff_ops,
            lines1=sp.lines1,
            lines2=sp.lines2,
        )
        for idx, sp in enumerate(merged)
    ]


def _classify_band(score: float, thresholds: dict[str, Any]) -> tuple[str, str]:
    low_max = float(thresholds.get("low_max", 25.0))
    moderate_max = float(thresholds.get("moderate_max", 60.0))
    if score <= low_max:
        return "low", "Low Overlap"
    if score <= moderate_max:
        return "moderate", "Moderate Overlap"
    return "high", "High Overlap"


def _compute_confidence(
    doc1: PreprocessedDocument,
    doc2: PreprocessedDocument,
    *,
    quality1: str,
    quality2: str,
    calibrated_score: float,
    thresholds: dict[str, Any],
    span_count: int,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    min_tokens = min(len(doc1.tokens), len(doc2.tokens))
    low_max = float(thresholds.get("low_max", 25.0))
    moderate_max = float(thresholds.get("moderate_max", 60.0))

    downgrades = 0
    if min_tokens < 30:
        downgrades += 2
        reasons.append(
            f"Short comparable text ({min_tokens} non-ignored tokens) "
            "limits statistical reliability."
        )
    elif min_tokens < 75:
        downgrades += 1
        reasons.append(f"Relatively brief text ({min_tokens} comparable tokens) reduces certainty.")

    if quality1 == "poor" or quality2 == "poor":
        downgrades += 2
        reasons.append("PDF text extraction quality is poor on at least one document.")
    elif quality1 == "degraded" or quality2 == "degraded":
        downgrades += 1
        reasons.append("Minor extraction warnings detected; verify preview text directly.")

    if abs(calibrated_score - low_max) <= 5.0 or abs(calibrated_score - moderate_max) <= 5.0:
        downgrades += 1
        reasons.append("Overall score sits close to a similarity band boundary.")

    if span_count == 0 and calibrated_score > low_max:
        downgrades += 1
        reasons.append("Lexical overlap appears without contiguous multi-token spans.")

    if not reasons:
        reasons.append(
            f"Clean extraction across {min_tokens}+ comparable tokens "
            "with consistent signal agreement."
        )

    if downgrades >= 2:
        return "low", reasons
    if downgrades == 1:
        return "medium", reasons
    return "high", reasons


def _template_shingle_hashes(
    template_text: str,
    profile: DocumentProfile,
    rules: IgnoreRules,
) -> set[int]:
    if not template_text.strip():
        return set()
    tpl_rules = IgnoreRules(
        ignore_headers=rules.ignore_headers,
        ignore_quotes=False,
        ignore_references=False,
        ignore_questions=False,
        mask_entities=rules.mask_entities,
    )
    preprocessed = preprocess_document(template_text, profile, tpl_rules)
    return {h for _, h in build_shingles(preprocessed.tokens, k=profile.k_shingle)}


def analyze_documents(
    text1: str,
    text2: str,
    file1_name: str,
    file2_name: str,
    *,
    profile_name: str = "essay",
    ignore_rules: IgnoreRules | None = None,
    encoder: SemanticEncoder | None = None,
    model_name: str = "all-MiniLM-L6-v2",
    extraction_warnings1: list[str] | None = None,
    extraction_warnings2: list[str] | None = None,
    quality1: str = "good",
    quality2: str = "good",
    calibration: dict[str, Any] | None = None,
) -> ComparisonResult:
    """Run P0/P1 document comparison pipeline and return calibrated directional results."""
    cal = calibration or load_calibration()
    profile = get_profile(profile_name, calibration=cal)
    rules = ignore_rules or IgnoreRules(
        ignore_headers=profile.default_ignore_headers,
        mask_entities=profile.default_mask_entities,
    )

    doc1 = preprocess_document(text1, profile, rules)
    doc2 = preprocess_document(text2, profile, rules)

    template_hashes = _template_shingle_hashes(rules.template_text, profile, rules)
    min_span_tok = max(profile.k_shingle + 1, profile.min_sentence_tokens - 2)
    shingle_res = align_shingled_spans(
        doc1.tokens,
        doc2.tokens,
        k=profile.k_shingle,
        window=profile.winnow_window,
        min_span_tokens=min_span_tok,
        template_hashes=template_hashes,
    )

    sem_res = align_semantic_units(
        doc1.units,
        doc2.units,
        threshold=profile.semantic_threshold,
        encoder=encoder,
        model_name=model_name,
    )

    tfidf_score = compute_lexical_tfidf_overlap(doc1, doc2, code_mode=profile.code_mode)
    common_words = _compute_common_keywords(doc1, doc2, code_mode=profile.code_mode)

    containment_a_in_b = round(
        max(
            shingle_res.exact_coverage_a,
            shingle_res.shingle_a_in_b,
            sem_res.semantic_a_in_b * 0.85,
        ),
        2,
    )
    containment_b_in_a = round(
        max(
            shingle_res.exact_coverage_b,
            shingle_res.shingle_b_in_a,
            sem_res.semantic_b_in_a * 0.85,
        ),
        2,
    )

    raw_signals = {
        "max_shingle_containment": max(shingle_res.shingle_a_in_b, shingle_res.shingle_b_in_a),
        "max_exact_coverage": max(shingle_res.exact_coverage_a, shingle_res.exact_coverage_b),
        "max_semantic_coverage": max(sem_res.semantic_a_in_b, sem_res.semantic_b_in_a),
        "tfidf_overlap": tfidf_score,
        "longest_span_norm": round(
            min(100.0, (shingle_res.longest_exact_tokens / 30.0) * 100.0), 2
        ),
    }

    weights_map = cal.get("weights") or {}
    total_w = sum(max(0.0, float(weights_map.get(k, 0.2))) for k in raw_signals) or 1.0

    signal_meta = [
        (
            "max_shingle_containment",
            "Winnowed Shingle Containment",
            "Max directional overlap of k-token sequences between Document A and Document B.",
        ),
        (
            "max_exact_coverage",
            "Local Aligned Span Coverage",
            "Share of document tokens covered by contiguous or near-exact aligned spans.",
        ),
        (
            "max_semantic_coverage",
            "Aligned Semantic Coverage",
            "Optimal 1-to-1 unit embedding matches above cosine threshold "
            f"{profile.semantic_threshold:.2f}.",
        ),
        (
            "tfidf_overlap",
            "Lexical TF-IDF Overlap",
            "Unigram and bigram TF-IDF similarity after stripping headers and masked entities.",
        ),
        (
            "longest_span_norm",
            "Longest Contiguous Span",
            "Length of the single longest exact/near-exact copied token run "
            "(scaled to 30+ tokens).",
        ),
    ]

    contributions: list[SignalContribution] = []
    weighted_sum = 0.0
    for key, label, tooltip in signal_meta:
        norm_w = max(0.0, float(weights_map.get(key, 0.2))) / total_w
        raw_val = round(raw_signals[key], 2)
        contrib = round(raw_val * norm_w, 2)
        weighted_sum += raw_val * norm_w
        contributions.append(
            SignalContribution(
                key=key,
                label=label,
                raw_score=raw_val,
                weight=round(norm_w * 100.0, 1),
                contribution=contrib,
                tooltip=tooltip,
            )
        )

    calibrated_score = round(max(0.0, min(100.0, weighted_sum)), 2)
    thresholds = cal.get("band_thresholds") or {}
    band, band_label = _classify_band(calibrated_score, thresholds)

    merged_spans = _merge_comparison_spans(
        doc1, doc2, shingle_res.spans, sem_res.aligned_pairs
    )

    confidence_level, confidence_reasons = _compute_confidence(
        doc1,
        doc2,
        quality1=quality1,
        quality2=quality2,
        calibrated_score=calibrated_score,
        thresholds=thresholds,
        span_count=len(merged_spans),
    )

    paragraphs1 = len([p for p in doc1.display_text.split("\n\n") if p.strip()])
    paragraphs2 = len([p for p in doc2.display_text.split("\n\n") if p.strip()])

    return ComparisonResult(
        api_version="2.0",
        profile=profile.name,
        calibrated_score=calibrated_score,
        band=band,
        band_label=band_label,
        confidence_level=confidence_level,
        confidence_reasons=confidence_reasons,
        disclaimer=DISCLAIMER_TEXT,
        containment_a_in_b=containment_a_in_b,
        containment_b_in_a=containment_b_in_a,
        shingle_a_in_b=shingle_res.shingle_a_in_b,
        shingle_b_in_a=shingle_res.shingle_b_in_a,
        exact_coverage_a=shingle_res.exact_coverage_a,
        exact_coverage_b=shingle_res.exact_coverage_b,
        semantic_coverage_a=sem_res.semantic_a_in_b,
        semantic_coverage_b=sem_res.semantic_b_in_a,
        longest_exact_tokens=shingle_res.longest_exact_tokens,
        signals=contributions,
        spans=merged_spans,
        text1=doc1.display_text,
        text2=doc2.display_text,
        file1_name=file1_name,
        file2_name=file2_name,
        summary1=DocumentSummary(
            words=len(doc1.display_text.split()),
            tokens=len(doc1.tokens),
            units=len(doc1.units),
            paragraphs=paragraphs1,
            headers_detected=doc1.headers_detected,
            entities_masked=doc1.entities_masked,
        ),
        summary2=DocumentSummary(
            words=len(doc2.display_text.split()),
            tokens=len(doc2.tokens),
            units=len(doc2.units),
            paragraphs=paragraphs2,
            headers_detected=doc2.headers_detected,
            entities_masked=doc2.entities_masked,
        ),
        common_words=common_words,
        extraction_warnings1=list(extraction_warnings1 or []),
        extraction_warnings2=list(extraction_warnings2 or []),
        quality1=quality1,
        quality2=quality2,
        ignore_rules={
            "ignore_headers": rules.ignore_headers,
            "ignore_quotes": rules.ignore_quotes,
            "ignore_references": rules.ignore_references,
            "ignore_questions": rules.ignore_questions,
            "mask_entities": rules.mask_entities,
            "has_template": bool(rules.template_text.strip()),
        },
    )
