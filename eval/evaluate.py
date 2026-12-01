"""Deterministic group-split evaluation harness for DraftDiff."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from draftdiff.nlp.analyzer import SemanticEncoder, analyze_documents
from draftdiff.nlp.profiles import IgnoreRules, get_profile, load_calibration

DATASET_PATH = Path(__file__).resolve().with_name("dataset.jsonl")
METRICS_PATH = Path(__file__).resolve().with_name("metrics.json")
DATASET_VERSION = "1.0.0"

FEATURE_KEYS = [
    "max_shingle_containment",
    "max_exact_coverage",
    "max_semantic_coverage",
    "tfidf_overlap",
    "longest_span_norm",
]


def load_dataset(path: Path = DATASET_PATH) -> tuple[list[dict[str, Any]], str]:
    """Load deterministic JSONL pairs and compute canonical SHA-256 dataset hash."""
    raw_bytes = path.read_bytes()
    dataset_hash = hashlib.sha256(raw_bytes).hexdigest()
    records = [
        json.loads(line)
        for line in raw_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    return records, dataset_hash


def group_split_dataset(
    records: list[dict[str, Any]],
    *,
    test_size: float = 0.34,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split pairs strictly by source_group_id so no source document leaks across splits."""
    groups = [rec["source_group_id"] for rec in records]
    y = [int(rec["is_positive"]) for rec in records]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(records, y, groups))
    train_records = [records[i] for i in train_idx]
    test_records = [records[i] for i in test_idx]

    train_groups = {r["source_group_id"] for r in train_records}
    test_groups = {r["source_group_id"] for r in test_records}
    assert not (train_groups & test_groups), "Source group leakage detected across splits"
    return train_records, test_records


def extract_feature_matrix(
    records: list[dict[str, Any]],
    *,
    calibration: dict[str, Any] | None = None,
    encoder: SemanticEncoder | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run analyzer over evaluation records and return (X_0_to_1, full_outputs)."""
    cal = calibration or load_calibration()
    rows: list[list[float]] = []
    outputs: list[dict[str, Any]] = []

    for rec in records:
        prof = get_profile(rec["profile"], calibration=cal)
        rules = IgnoreRules(
            ignore_headers=prof.default_ignore_headers,
            mask_entities=prof.default_mask_entities,
            template_text=rec.get("template_text", ""),
        )
        res = analyze_documents(
            rec["text1"],
            rec["text2"],
            f"{rec['id']}_a.txt",
            f"{rec['id']}_b.txt",
            profile_name=rec["profile"],
            ignore_rules=rules,
            encoder=encoder,
            calibration=cal,
        )
        by_key = {sig.key: sig.raw_score / 100.0 for sig in res.signals}
        rows.append([by_key[k] for k in FEATURE_KEYS])
        outputs.append(
            {
                "id": rec["id"],
                "profile": rec["profile"],
                "label_class": rec["label_class"],
                "is_positive": int(rec["is_positive"]),
                "calibrated_score": res.calibrated_score,
                "band": res.band,
                "confidence": res.confidence_level,
                "spans": res.spans,
                "containment_a_in_b": res.containment_a_in_b,
                "containment_b_in_a": res.containment_b_in_a,
            }
        )

    return np.asarray(rows, dtype=np.float64), outputs


def evaluate_predictions(
    outputs: list[dict[str, Any]],
    *,
    low_max: float,
) -> dict[str, Any]:
    """Compute binary ROC-AUC, precision/recall, per-class recall, and neg/pos gap."""
    y_true = np.array([o["is_positive"] for o in outputs], dtype=int)
    scores = np.array([o["calibrated_score"] for o in outputs], dtype=float)
    y_pred = (scores > low_max).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    auc = float(roc_auc_score(y_true, scores)) if len(set(y_true.tolist())) > 1 else 1.0

    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    mean_pos = float(pos_scores.mean()) if len(pos_scores) else 0.0
    mean_neg = float(neg_scores.mean()) if len(neg_scores) else 0.0
    gap = round(mean_pos - mean_neg, 2)

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in outputs:
        by_class[o["label_class"]].append(o)

    per_class: dict[str, dict[str, Any]] = {}
    for cls_name, items in sorted(by_class.items()):
        expected = items[0]["is_positive"]
        correct = sum(
            1 for it in items if (1 if it["calibrated_score"] > low_max else 0) == expected
        )
        cls_scores = [it["calibrated_score"] for it in items]
        per_class[cls_name] = {
            "count": len(items),
            "expected_positive": bool(expected),
            "accuracy": round(correct / len(items), 4),
            "mean_score": round(sum(cls_scores) / len(cls_scores), 2),
        }

    # Binary precision/recall by positive vs negative label
    cls_prec, cls_rec, _, cls_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )

    return {
        "count": len(outputs),
        "roc_auc": round(auc, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "negative_precision": round(float(cls_prec[0]), 4),
        "negative_recall": round(float(cls_rec[0]), 4),
        "positive_precision": round(float(cls_prec[1]), 4),
        "positive_recall": round(float(cls_rec[1]), 4),
        "support_negative": int(cls_sup[0]),
        "support_positive": int(cls_sup[1]),
        "mean_positive_score": round(mean_pos, 2),
        "mean_negative_score": round(mean_neg, 2),
        "score_gap": gap,
        "per_class": per_class,
    }


def main() -> None:
    records, dataset_hash = load_dataset()
    cal = load_calibration()
    train_records, test_records = group_split_dataset(records)

    _, train_out = extract_feature_matrix(train_records, calibration=cal)
    _, test_out = extract_feature_matrix(test_records, calibration=cal)

    low_max = float(cal["band_thresholds"]["low_max"])
    report = {
        "dataset_version": DATASET_VERSION,
        "dataset_hash": dataset_hash,
        "calibration_version": cal.get("version"),
        "train_val": evaluate_predictions(train_out, low_max=low_max),
        "test": evaluate_predictions(test_out, low_max=low_max),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
