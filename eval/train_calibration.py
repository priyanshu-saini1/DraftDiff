"""Train interpretable logistic-regression weights and band thresholds on group-split data."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from draftdiff.nlp.profiles import CALIBRATION_PATH, DEFAULT_CALIBRATION
from eval.evaluate import (
    DATASET_VERSION,
    FEATURE_KEYS,
    METRICS_PATH,
    evaluate_predictions,
    extract_feature_matrix,
    group_split_dataset,
    load_dataset,
)


def _tune_on_train_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> tuple[dict[str, float], float, float, float]:
    """Select L2 regularization C and low/moderate band thresholds via GroupKFold CV."""
    n_splits = min(4, len(set(groups_train.tolist())))
    gkf = GroupKFold(n_splits=n_splits)

    best_c = 1.0
    best_cv_f1 = -1.0
    for c_val in (0.25, 0.5, 1.0, 2.0, 5.0):
        fold_f1s: list[float] = []
        for tr_i, val_i in gkf.split(X_train, y_train, groups_train):
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            clf.fit(X_train[tr_i], y_train[tr_i])
            preds = clf.predict(X_train[val_i])
            fold_f1s.append(float(f1_score(y_train[val_i], preds, zero_division=0)))
        mean_f1 = sum(fold_f1s) / max(1, len(fold_f1s))
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_c = c_val

    final_lr = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
    final_lr.fit(X_train, y_train)

    # Keep interpretable non-negative signal weights summing to 1.0
    raw_coefs = np.maximum(0.05, final_lr.coef_[0])
    norm_weights = raw_coefs / raw_coefs.sum()
    weights = {k: round(float(w), 4) for k, w in zip(FEATURE_KEYS, norm_weights, strict=True)}
    # Fix rounding drift on last key
    diff = round(1.0 - sum(weights.values()), 4)
    weights[FEATURE_KEYS[-1]] = round(weights[FEATURE_KEYS[-1]] + diff, 4)

    # Compute weighted scores on train/val to tune low_max cleanly without leaking test
    train_weighted = (X_train @ np.array([weights[k] for k in FEATURE_KEYS])) * 100.0
    best_low = 20.0
    best_thresh_f1 = -1.0
    for cand in np.linspace(12.0, 35.0, 47):
        preds = (train_weighted > cand).astype(int)
        score = float(f1_score(y_train, preds, zero_division=0))
        if score > best_thresh_f1:
            best_thresh_f1 = score
            best_low = float(cand)

    # Place moderate_max cleanly between partial/paraphrase median and verbatim copy high scores
    pos_scores = train_weighted[y_train == 1]
    moderate_max = float(round(max(best_low + 25.0, float(np.percentile(pos_scores, 55))), 1))

    return weights, float(final_lr.intercept_[0]), round(best_low, 1), min(75.0, moderate_max)


def _tune_semantic_threshold(
    train_records: list[dict[str, Any]],
    base_cal: dict[str, Any],
) -> float:
    """Tune prose semantic alignment threshold strictly on train_val split."""
    best_tau = 0.56
    best_score = -1.0
    for cand in (0.54, 0.58, 0.62, 0.66, 0.70):
        cand_cal = json.loads(json.dumps(base_cal))
        cand_cal["profiles"]["essay"]["semantic_threshold"] = cand
        _, outs = extract_feature_matrix(train_records, calibration=cand_cal)
        eval_res = evaluate_predictions(outs, low_max=15.0)
        # Maximize F1 + positive/negative score gap bonus
        objective = eval_res["f1"] + (eval_res["score_gap"] / 500.0)
        if objective > best_score:
            best_score = objective
            best_tau = cand
    return best_tau


def train_and_save() -> dict[str, Any]:
    """Run deterministic group-split calibration and write calibration.json & metrics.json."""
    records, dataset_hash = load_dataset()
    train_records, test_records = group_split_dataset(records, test_size=0.34, random_state=42)

    base_cal = json.loads(json.dumps(DEFAULT_CALIBRATION))
    tuned_tau = _tune_semantic_threshold(train_records, base_cal)
    base_cal["profiles"]["essay"]["semantic_threshold"] = tuned_tau
    base_cal["profiles"]["resume"]["semantic_threshold"] = round(min(0.76, tuned_tau + 0.08), 2)

    X_train, _ = extract_feature_matrix(train_records, calibration=base_cal)
    y_train = np.array([int(r["is_positive"]) for r in train_records], dtype=int)
    groups_train = np.array([r["source_group_id"] for r in train_records])

    weights, intercept, low_max, moderate_max = _tune_on_train_val(
        X_train, y_train, groups_train
    )

    calibrated: dict[str, Any] = {
        "version": "1.0.0",
        "dataset_version": DATASET_VERSION,
        "dataset_hash": dataset_hash,
        "feature_names": FEATURE_KEYS,
        "weights": weights,
        "intercept": round(intercept, 4),
        "band_thresholds": {
            "low_max": low_max,
            "moderate_max": moderate_max,
        },
        "profiles": base_cal["profiles"],
    }

    # Evaluate once on train/val and once on held-out test using learned parameters
    _, train_outputs = extract_feature_matrix(train_records, calibration=calibrated)
    _, test_outputs = extract_feature_matrix(test_records, calibration=calibrated)

    train_metrics = evaluate_predictions(train_outputs, low_max=low_max)
    test_metrics = evaluate_predictions(test_outputs, low_max=low_max)

    calibrated["metrics"] = {
        "train_val": train_metrics,
        "test": test_metrics,
    }

    CALIBRATION_PATH.write_text(json.dumps(calibrated, indent=2) + "\n", encoding="utf-8")

    metrics_doc = {
        "dataset_version": DATASET_VERSION,
        "dataset_hash": dataset_hash,
        "train_groups": sorted({r["source_group_id"] for r in train_records}),
        "test_groups": sorted({r["source_group_id"] for r in test_records}),
        "band_thresholds": calibrated["band_thresholds"],
        "weights": weights,
        "train_val": train_metrics,
        "test": test_metrics,
    }
    METRICS_PATH.write_text(json.dumps(metrics_doc, indent=2) + "\n", encoding="utf-8")
    return calibrated


if __name__ == "__main__":
    result = train_and_save()
    print(json.dumps(result, indent=2))
