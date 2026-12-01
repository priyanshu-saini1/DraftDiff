"""On-demand ReportLab PDF generation for DraftDiff comparison reports."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ACCENT_SLATE = colors.HexColor("#0c4a6e")
INK_DARK = colors.HexColor("#26292e")
INK_MUTED = colors.HexColor("#525866")
PAPER_TINT = colors.HexColor("#f5f2eb")
BORDER_GRAY = colors.HexColor("#d8d2c5")
WARN_BG = colors.HexColor("#fef3c7")


def _truncate(value: str, limit: int = 220) -> str:
    text = value.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def build_pdf_report(result: dict[str, Any]) -> io.BytesIO:
    """Generate a DraftDiff document comparison PDF into memory on demand."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="DraftDiff — Document Comparison Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=23,
        textColor=INK_DARK,
        alignment=0,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=INK_MUTED,
        spaceAfter=10,
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerBox",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=INK_DARK,
        backColor=WARN_BG,
        borderPadding=8,
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=ACCENT_SLATE,
        spaceBefore=10,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=INK_DARK,
    )
    header_cell_style = ParagraphStyle(
        "TableHeaderCell",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    report_id = escape(str(result.get("report_id") or result.get("analysis_id") or "—"))
    band_label = escape(str(result.get("band_label", "Low Overlap")))
    confidence = result.get("confidence") or {}
    conf_level = escape(str(confidence.get("level", "medium")).capitalize())
    profile = escape(str(result.get("profile", "essay")).capitalize())
    containment = result.get("containment") or {}
    coverage = result.get("coverage") or {}
    disclaimer = escape(
        str(
            result.get(
                "disclaimer",
                "Text overlap is not proof of unauthorized copying. Review the matched passages.",
            )
        )
    )

    story: list[Any] = [
        Paragraph("DraftDiff — Document Comparison Report", title_style),
        Paragraph(
            f"Generated {timestamp} &nbsp;|&nbsp; Profile: {profile} &nbsp;|&nbsp; "
            f"Report ID: {report_id[:16]}…",
            subtitle_style,
        ),
        Paragraph(disclaimer, disclaimer_style),
        Paragraph(
            f"<b>Similarity Band:</b> {band_label} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Confidence:</b> {conf_level}<br/>"
            f"<b>Doc A contained in Doc B:</b> {escape(str(containment.get('a_in_b', 0)))}% "
            f"&nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Doc B contained in Doc A:</b> {escape(str(containment.get('b_in_a', 0)))}%",
            ParagraphStyle(
                "SummaryCallout",
                parent=cell_style,
                fontSize=10.5,
                leading=15,
                backColor=PAPER_TINT,
                borderPadding=8,
                spaceAfter=10,
            ),
        ),
    ]

    base_table_style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT_SLATE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PAPER_TINT]),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
    )

    s1 = result.get("summary1") or {}
    s2 = result.get("summary2") or {}
    story.append(Paragraph("Directional Coverage & Document Overview", section_style))
    doc_rows = [
        [
            Paragraph("Metric", header_cell_style),
            Paragraph("Document A", header_cell_style),
            Paragraph("Document B", header_cell_style),
        ],
        [
            Paragraph("Document Name", cell_style),
            Paragraph(escape(str(result.get("file1_name", "Document A"))), cell_style),
            Paragraph(escape(str(result.get("file2_name", "Document B"))), cell_style),
        ],
        [
            Paragraph("Comparable Tokens / Words", cell_style),
            Paragraph(
                f"{escape(str(s1.get('tokens', 0)))} / {escape(str(s1.get('words', 0)))}",
                cell_style,
            ),
            Paragraph(
                f"{escape(str(s2.get('tokens', 0)))} / {escape(str(s2.get('words', 0)))}",
                cell_style,
            ),
        ],
        [
            Paragraph("Exact Span Coverage", cell_style),
            Paragraph(f"{escape(str(coverage.get('exact_a', 0)))}%", cell_style),
            Paragraph(f"{escape(str(coverage.get('exact_b', 0)))}%", cell_style),
        ],
        [
            Paragraph("Aligned Semantic Coverage", cell_style),
            Paragraph(f"{escape(str(coverage.get('semantic_a', 0)))}%", cell_style),
            Paragraph(f"{escape(str(coverage.get('semantic_b', 0)))}%", cell_style),
        ],
    ]
    doc_table = Table(doc_rows, colWidths=[2.0 * inch, 2.6 * inch, 2.6 * inch])
    doc_table.setStyle(base_table_style)
    story.append(doc_table)

    signals = result.get("signals") or []
    story.append(Paragraph("Signal Contributions", section_style))
    signal_rows = [
        [
            Paragraph("Signal", header_cell_style),
            Paragraph("Raw Score", header_cell_style),
            Paragraph("Weight", header_cell_style),
            Paragraph("Contribution", header_cell_style),
        ]
    ]
    for sig in signals:
        signal_rows.append(
            [
                Paragraph(escape(str(sig.get("label", ""))), cell_style),
                Paragraph(f"{escape(str(sig.get('raw_score', 0)))}%", cell_style),
                Paragraph(f"{escape(str(sig.get('weight', 0)))}%", cell_style),
                Paragraph(f"+{escape(str(sig.get('contribution', 0)))} pts", cell_style),
            ]
        )
    signal_table = Table(signal_rows, colWidths=[3.3 * inch, 1.3 * inch, 1.2 * inch, 1.4 * inch])
    signal_table.setStyle(base_table_style)
    story.append(signal_table)

    ext_warn = result.get("extraction_warnings") or {}
    all_warnings = [
        *[f"Doc A: {w}" for w in (ext_warn.get("doc1") or [])],
        *[f"Doc B: {w}" for w in (ext_warn.get("doc2") or [])],
    ]
    if all_warnings:
        story.append(Paragraph("Extraction & Confidence Notes", section_style))
        for w in all_warnings:
            story.append(Paragraph(f"• {escape(w)}", cell_style))

    spans = result.get("spans") or []
    story.append(Paragraph(f"Matched Passages ({len(spans)} total)", section_style))
    if spans:
        pair_rows = [
            [
                Paragraph("Type / Score", header_cell_style),
                Paragraph("Document A Excerpt", header_cell_style),
                Paragraph("Document B Excerpt", header_cell_style),
                Paragraph("Why Matched", header_cell_style),
            ]
        ]
        for sp in spans[:15]:
            mtype = escape(str(sp.get("match_type", "exact")).replace("_", " "))
            pair_rows.append(
                [
                    Paragraph(f"{mtype}<br/>{escape(str(sp.get('score', 0)))}%", cell_style),
                    Paragraph(escape(_truncate(str(sp.get("excerpt1", "")), 160)), cell_style),
                    Paragraph(escape(_truncate(str(sp.get("excerpt2", "")), 160)), cell_style),
                    Paragraph(escape(_truncate(str(sp.get("reason", "")), 140)), cell_style),
                ]
            )
        pair_table = Table(
            pair_rows,
            colWidths=[0.95 * inch, 2.15 * inch, 2.15 * inch, 1.95 * inch],
        )
        pair_table.setStyle(base_table_style)
        story.append(pair_table)
    else:
        story.append(Spacer(1, 4))
        story.append(
            Paragraph("No exact spans or semantic unit pairs exceeded thresholds.", cell_style)
        )

    doc.build(story)
    buffer.seek(0)
    return buffer
