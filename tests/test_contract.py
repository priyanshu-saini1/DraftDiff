"""Schema/contract tests for v2.0 API fields, deprecated legacy keys, and UI pages."""

from __future__ import annotations

import io


def test_check_api_contract_v2_and_deprecated_legacy_keys(client) -> None:
    res = client.post(
        "/check",
        data={
            "file1": (
                io.BytesIO(
                    b"Distributed consensus algorithms guarantee state replication "
                    b"despite network partitions."
                ),
                "doc_a.txt",
            ),
            "file2": (
                io.BytesIO(
                    b"Distributed consensus algorithms guarantee state replication "
                    b"despite network partitions."
                ),
                "doc_b.txt",
            ),
            "profile": "essay",
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_json()

    # v2.0 contract keys
    assert body["api_version"] == "2.0"
    assert isinstance(body["report_id"], str) and len(body["report_id"]) >= 32
    assert body["expires_in_seconds"] == 1800
    assert isinstance(body["expires_at_epoch"], float)
    assert body["profile"] == "essay"
    assert body["band"] in {"low", "moderate", "high"}
    assert body["band_label"] in {"Low Overlap", "Moderate Overlap", "High Overlap"}
    assert body["confidence"]["level"] in {"low", "medium", "high"}
    assert isinstance(body["confidence"]["reasons"], list)
    assert body["disclaimer"] == (
        "Text overlap is not proof of unauthorized copying. Review the matched passages."
    )

    assert set(body["containment"].keys()) == {
        "a_in_b",
        "b_in_a",
        "shingle_a_in_b",
        "shingle_b_in_a",
    }
    assert set(body["coverage"].keys()) == {
        "exact_a",
        "exact_b",
        "semantic_a",
        "semantic_b",
        "longest_exact_tokens",
        "matched_span_count",
    }
    assert isinstance(body["signals"], list) and len(body["signals"]) == 5
    for sig in body["signals"]:
        assert {"key", "label", "raw_score", "weight", "contribution", "tooltip"} <= set(sig.keys())

    assert isinstance(body["spans"], list) and len(body["spans"]) == 1
    sp = body["spans"][0]
    assert {"id", "match_type", "start1", "end1", "start2", "end2", "reason", "diff_ops"} <= set(
        sp.keys()
    )
    assert set(body["extraction_warnings"].keys()) == {"doc1", "doc2", "quality1", "quality2"}

    # Deprecated legacy compatibility keys
    for key in (
        "words1",
        "words2",
        "text1",
        "text2",
        "similarity",
        "status",
        "file1_name",
        "file2_name",
        "sentences1",
        "sentences2",
        "paragraphs1",
        "paragraphs2",
        "common_words",
        "matched_sentences",
        "matched_count",
        "breakdown",
        "analysis_id",
    ):
        assert key in body, f"Missing deprecated compatibility key: {key}"


def test_branding_disclaimer_and_limits_page(client) -> None:
    home = client.get("/")
    assert home.status_code == 200
    html = home.data.decode("utf-8")
    assert "DraftDiff — Document Comparison Workbench" in html
    assert "Compare Documents" in html
    assert ("plag" + "detect") not in html.lower()
    assert ("plag" + "iar") not in html.lower()
    assert "Text overlap is not proof of unauthorized copying. Review the matched passages." in html

    limits = client.get("/limits")
    assert limits.status_code == 200
    limits_html = limits.data.decode("utf-8")
    assert "Methodology, calibration &amp; known limits" in limits_html
    assert "ROC-AUC" in limits_html
