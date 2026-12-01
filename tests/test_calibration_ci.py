"""CI calibration regression gate verifying dataset integrity and held-out metrics."""

from __future__ import annotations

from draftdiff.nlp.analyzer import analyze_documents
from draftdiff.nlp.profiles import load_calibration
from eval.evaluate import (
    evaluate_predictions,
    extract_feature_matrix,
    group_split_dataset,
    load_dataset,
)


def test_calibration_matches_dataset_hash_and_held_out_baseline() -> None:
    records, dataset_hash = load_dataset()
    cal = load_calibration()

    assert cal["dataset_hash"] == dataset_hash, (
        "eval/dataset.jsonl changed without regenerating draftdiff/nlp/calibration.json"
    )

    train_records, test_records = group_split_dataset(records, test_size=0.34, random_state=42)
    train_groups = {r["source_group_id"] for r in train_records}
    test_groups = {r["source_group_id"] for r in test_records}
    assert not (train_groups & test_groups)

    _, test_outputs = extract_feature_matrix(test_records, calibration=cal)
    low_max = float(cal["band_thresholds"]["low_max"])
    metrics = evaluate_predictions(test_outputs, low_max=low_max)

    # Committed baseline quality floor on held-out test set
    assert metrics["roc_auc"] >= 0.90
    assert metrics["f1"] >= 0.85
    assert metrics["negative_recall"] >= 0.90
    assert metrics["score_gap"] >= 45.0


def test_calibration_regression_unrelated_resumes_in_dataset() -> None:
    records, _ = load_dataset()
    cal = load_calibration()
    resume_negs = [
        r
        for r in records
        if r["profile"] == "resume" and r["label_class"] == "same_template_diff_author"
    ]
    assert len(resume_negs) >= 2
    for rec in resume_negs:
        res = analyze_documents(
            rec["text1"],
            rec["text2"],
            "r1.txt",
            "r2.txt",
            profile_name="resume",
            calibration=cal,
        )
        assert res.band == "low"
        assert len(res.spans) == 0
