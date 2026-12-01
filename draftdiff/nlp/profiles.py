"""Document-type profiles, configurable ignore rules, and calibration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CALIBRATION_PATH = Path(__file__).resolve().with_name("calibration.json")

DEFAULT_CALIBRATION: dict[str, Any] = {
    "version": "1.0.0",
    "dataset_version": "1.0.0",
    "dataset_hash": "",
    "feature_names": [
        "max_shingle_containment",
        "max_exact_coverage",
        "max_semantic_coverage",
        "tfidf_overlap",
        "longest_span_norm",
    ],
    "weights": {
        "max_shingle_containment": 0.30,
        "max_exact_coverage": 0.25,
        "max_semantic_coverage": 0.25,
        "tfidf_overlap": 0.10,
        "longest_span_norm": 0.10,
    },
    "intercept": -2.2,
    "band_thresholds": {
        "low_max": 25.0,
        "moderate_max": 60.0,
    },
    "profiles": {
        "essay": {"semantic_threshold": 0.72, "k_shingle": 5, "min_sentence_tokens": 8},
        "resume": {"semantic_threshold": 0.76, "k_shingle": 4, "min_sentence_tokens": 6},
        "code": {"semantic_threshold": 0.78, "k_shingle": 5, "min_sentence_tokens": 4},
    },
}


@dataclass(frozen=True)
class DocumentProfile:
    """Processing parameters tailored to a document domain."""

    name: str
    label: str
    k_shingle: int
    winnow_window: int
    min_sentence_tokens: int
    semantic_threshold: float
    default_mask_entities: bool
    default_ignore_headers: bool
    code_mode: bool = False


@dataclass(frozen=True)
class IgnoreRules:
    """User-configurable exclusion rules for document preprocessing."""

    ignore_headers: bool = True
    ignore_quotes: bool = False
    ignore_references: bool = False
    ignore_questions: bool = False
    mask_entities: bool = True
    template_text: str = ""


def load_calibration(path: Path = CALIBRATION_PATH) -> dict[str, Any]:
    """Load committed calibration weights/thresholds or fall back safely to defaults."""
    if not path.exists():
        return dict(DEFAULT_CALIBRATION)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "weights" not in data:
            return dict(DEFAULT_CALIBRATION)
        return data
    except Exception:
        return dict(DEFAULT_CALIBRATION)


def get_profile(
    name: str | None,
    *,
    calibration: dict[str, Any] | None = None,
) -> DocumentProfile:
    """Resolve a DocumentProfile ('essay', 'resume', or 'code') with calibrated defaults."""
    cal = calibration or load_calibration()
    prof_cal = (cal.get("profiles") or {}).get((name or "essay").strip().lower(), {})
    key = (name or "essay").strip().lower()

    if key == "resume":
        return DocumentProfile(
            name="resume",
            label="Resume / CV",
            k_shingle=int(prof_cal.get("k_shingle", 4)),
            winnow_window=3,
            min_sentence_tokens=int(prof_cal.get("min_sentence_tokens", 6)),
            semantic_threshold=float(prof_cal.get("semantic_threshold", 0.76)),
            default_mask_entities=True,
            default_ignore_headers=True,
            code_mode=False,
        )

    if key == "code":
        return DocumentProfile(
            name="code",
            label="Source Code",
            k_shingle=int(prof_cal.get("k_shingle", 5)),
            winnow_window=4,
            min_sentence_tokens=int(prof_cal.get("min_sentence_tokens", 4)),
            semantic_threshold=float(prof_cal.get("semantic_threshold", 0.68)),
            default_mask_entities=False,
            default_ignore_headers=True,
            code_mode=True,
        )

    return DocumentProfile(
        name="essay",
        label="Essay / Prose",
        k_shingle=int(prof_cal.get("k_shingle", 5)),
        winnow_window=4,
        min_sentence_tokens=int(prof_cal.get("min_sentence_tokens", 8)),
        semantic_threshold=float(prof_cal.get("semantic_threshold", 0.58)),
        default_mask_entities=True,
        default_ignore_headers=True,
        code_mode=False,
    )
