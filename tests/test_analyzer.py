"""Unit tests for preprocessing, PyMuPDF PDF extraction quality, and shingling/alignment."""

from __future__ import annotations

import io

import docx
import pytest
from reportlab.pdfgen import canvas
from werkzeug.datastructures import FileStorage

from draftdiff.nlp.analyzer import align_semantic_units, analyze_documents
from draftdiff.nlp.extractor import (
    ExtractionError,
    extract_text_from_paste,
    extract_text_from_upload,
)
from draftdiff.nlp.preprocessor import preprocess_document
from draftdiff.nlp.profiles import IgnoreRules, get_profile
from draftdiff.nlp.shingling import align_shingled_spans
from tests.helpers import DeterministicTestEncoder


def _make_storage(data: bytes, filename: str) -> FileStorage:
    return FileStorage(stream=io.BytesIO(data), filename=filename)


def test_pdf_extraction_repairs_hyphens_bullets_and_flags_empty_pages() -> None:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, "Inter-")
    c.drawString(72, 705, "national standards ensure document")
    c.drawString(72, 690, "• First consistent bullet item here.")
    c.showPage()
    # Second blank/scanned page
    c.showPage()
    c.save()

    out = extract_text_from_upload(_make_storage(buf.getvalue(), "multi.pdf"))
    assert out.page_count == 2
    assert "International" in out.text or "Inter-" not in out.text
    assert "- First consistent bullet item here." in out.text
    assert out.quality == "degraded"
    assert any("scanned pages" in w for w in out.warnings)


def test_extractor_rejects_binary_fake_pdf_and_truncates_over_word_limit() -> None:
    with pytest.raises(ExtractionError, match="binary"):
        extract_text_from_upload(_make_storage(b"\x89PNG\r\n\x00\x00IHDR", "img.txt"))

    with pytest.raises(ExtractionError, match="not a valid PDF"):
        extract_text_from_upload(_make_storage(b"not a pdf", "fake.pdf"))

    pasted = extract_text_from_paste(" ".join(["word"] * 100), "Draft", max_words=40)
    assert pasted.words_extracted == 40
    assert any("truncated" in w for w in pasted.warnings)


def test_docx_extraction_reads_paragraphs_and_tables() -> None:
    doc = docx.Document()
    doc.add_paragraph("Document comparison paragraph extracted cleanly.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Coverage"
    buf = io.BytesIO()
    doc.save(buf)

    out = extract_text_from_upload(_make_storage(buf.getvalue(), "doc.docx"))
    assert "Document comparison paragraph" in out.text
    assert "Metric | Coverage" in out.text


def test_preprocessor_masks_entities_headers_and_filters_short_sentences() -> None:
    text = (
        "Summary\n"
        "Contact: jane.smith@example.test | +1 555-0199 | https://example.test | "
        "2021 - 2024 | 99.5%\n"
        "Too short line.\n"
        "This longer substantive engineering sentence explains how index compression saves "
        "memory.\n"
    )
    prof = get_profile("essay")
    doc = preprocess_document(text, prof, IgnoreRules(ignore_headers=True, mask_entities=True))

    assert doc.headers_detected >= 1
    assert doc.entities_masked >= 4
    assert "jane.smith" not in doc.cleaned_text
    assert "555" not in doc.cleaned_text
    assert "2021" not in doc.cleaned_text
    assert all("short" not in unit.text.lower() for unit in doc.units)
    assert len(doc.units) == 1
    assert "index compression" in doc.units[0].text


def test_shingling_and_local_alignment_preserve_exact_display_offsets() -> None:
    text1 = (
        "Preface sentence introducing the system.\n\n"
        "Distributed log compaction merges historical segments while preserving "
        "strict key ordering guarantees across partitioned storage shards."
    )
    text2 = (
        "Completely separate introductory remarks.\n\n"
        "Distributed log compaction merges historical segments while keeping "
        "strict key ordering guarantees across partitioned storage shards."
    )
    prof = get_profile("essay")
    d1 = preprocess_document(text1, prof, IgnoreRules())
    d2 = preprocess_document(text2, prof, IgnoreRules())

    res = align_shingled_spans(d1.tokens, d2.tokens, k=5, window=4, min_span_tokens=6)
    assert res.shingle_a_in_b >= 25.0
    assert res.exact_coverage_a > 50.0
    assert len(res.spans) == 1
    sp = res.spans[0]
    assert sp.match_type == "near_exact"
    assert "Distributed log compaction" in text1[sp.start1 : sp.end1]
    assert any(op["op"] == "delete" for op in sp.diff_ops)


def test_directional_containment_handles_asymmetric_partial_copy(
    stub_encoder: DeterministicTestEncoder,
) -> None:
    shared_para = (
        "Allosteric enzymes regulate cellular metabolic flux by shifting conformational equilibria "
        "when effector ligands bind outside the active catalytic cleft."
    )
    long_doc = "\n\n".join(
        [
            "Mitochondrial inner membranes sustain steep electrochemical proton gradients "
            "via oxidative phosphorylation.",
            shared_para,
            "Ribosomal peptidyl transferase centers catalyze peptide bond synthesis "
            "without direct metal ion cofactors.",
            "Pentose phosphate shunts supply cytosolic NADPH required for reductive "
            "lipid biosynthesis.",
        ]
    )

    res = analyze_documents(
        shared_para,
        long_doc,
        "excerpt.txt",
        "thesis.txt",
        profile_name="essay",
        encoder=stub_encoder,
    )
    assert res.containment_a_in_b > 75.0
    assert res.containment_b_in_a < 45.0
    assert res.exact_coverage_a > 75.0
    assert res.exact_coverage_b < 45.0


def test_unrelated_resumes_regression_land_in_low_band_with_zero_matches(
    stub_encoder: DeterministicTestEncoder,
) -> None:
    resume1 = (
        "Alex Mercer\n"
        "Email: alex.mercer@example.test | Phone: +1 555-0101 | "
        "https://github.example.test/amercer\n\n"
        "Summary\n"
        "Backend engineer specializing in distributed event pipelines and query optimization.\n\n"
        "Experience\n2021 - 2024\n"
        "- Designed idempotent Kafka consumers processing daily shipment telemetry events "
        "cleanly.\n"
        "Education\n2017 - 2021\nB.S. Computer Science, Harborview Technical Institute\n\n"
        "Skills\nPython, Go, PostgreSQL, Docker"
    )
    resume2 = (
        "Jordan Blake\n"
        "Email: jordan.blake@example.test | Phone: +1 555-0199 | "
        "https://github.example.test/jblake\n\n"
        "Summary\n"
        "Frontend accessibility architect focused on vector editors and browser rendering "
        "performance.\n\n"
        "Experience\n2021 - 2024\n"
        "- Built keyboard-accessible SVG vector annotation tools with deterministic undo "
        "history.\n"
        "Education\n2017 - 2021\nB.A. Interaction Design, Cascade State College\n\n"
        "Skills\nTypeScript, WebGL, CSS Grid, Playwright"
    )

    res = analyze_documents(
        resume1,
        resume2,
        "resume1.txt",
        "resume2.txt",
        profile_name="resume",
        encoder=stub_encoder,
    )
    assert res.band == "low"
    assert len(res.spans) == 0


def test_code_profile_strips_comments_and_boilerplate_imports(
    stub_encoder: DeterministicTestEncoder,
) -> None:
    code1 = (
        "import sys\nimport json\n# compute invoice\n"
        "def invoice_total(rows):\n    return sum(r['price'] * r['qty'] for r in rows)\n"
    )
    code2 = (
        "import sys\nimport json\n# filter users\n"
        "def active_users(rows):\n    return [r['name'] for r in rows if r['active']]\n"
    )
    res = analyze_documents(
        code1, code2, "a.py", "b.py", profile_name="code", encoder=stub_encoder
    )
    assert res.band == "low"
    assert res.exact_coverage_a == 0.0


def test_semantic_alignment_threshold_filters_weak_pairs(
    stub_encoder: DeterministicTestEncoder,
) -> None:
    prof = get_profile("essay")
    d1 = preprocess_document(
        "Quantitative thermodynamics predicts steam turbine efficiency cleanly across plants.",
        prof,
        IgnoreRules(),
    )
    d2 = preprocess_document("zzzz qqqq xxxx jjjj vvvv kkkk wwww bbbb.", prof, IgnoreRules())
    aligned = align_semantic_units(d1.units, d2.units, threshold=0.72, encoder=stub_encoder)
    assert aligned.aligned_pairs == []
    assert aligned.semantic_a_in_b == 0.0
