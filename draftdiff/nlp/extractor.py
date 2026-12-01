"""Validated text extraction with PyMuPDF PDF repair and extraction-quality warnings."""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import docx
import pymupdf
from werkzeug.datastructures import FileStorage

BULLET_CHARS_RE = re.compile(r"^[\s]*[\uf0b7\uf0a7\uf076\uf0d8\uf0fc•●▪▫◦‣⁃]+[\s]*", re.MULTILINE)
INLINE_BULLET_RE = re.compile(r"[\uf0b7\uf0a7\uf076\uf0d8\uf0fc•●▪▫◦‣⁃]+")
SOFT_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class ExtractionError(ValueError):
    """Raised when an uploaded file or pasted text cannot be extracted safely."""


@dataclass(frozen=True)
class ExtractionOutput:
    """Extracted document text alongside structural quality diagnostics."""

    text: str
    filename: str
    page_count: int = 1
    words_extracted: int = 0
    quality: str = "good"
    warnings: list[str] = field(default_factory=list)


def _apply_limits(
    text: str,
    *,
    max_chars: int,
    max_words: int,
    warnings: list[str],
) -> tuple[str, int]:
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
        warnings.append(f"Document truncated to the {max_words:,}-word analysis limit.")
        words = words[:max_words]
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
        warnings.append(f"Document truncated to the {max_chars:,}-character limit.")
        words = text.split()
    return text, len(words)


def _reflow_pdf_lines(page_text: str) -> str:
    """Repair soft PDF line breaks while preserving headings, bullets, and paragraph breaks."""
    lines = page_text.split("\n")
    out: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        if (
            out
            and out[-1] != ""
            and not out[-1].endswith((".", "!", "?", ":", ";"))
            and not line.startswith(("- ", "* "))
            and not re.match(r"^(?:\d+[.)]|[A-Z][A-Z0-9\s]{2,40}$)", line)
            and (line[0].islower() or out[-1].endswith(","))
        ):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def _clean_pdf_text(raw_pages: list[str]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    empty_pages = 0
    cleaned_pages: list[str] = []
    pua_or_replacement = 0
    total_chars = 0

    for page_raw in raw_pages:
        total_chars += len(page_raw)
        for ch in page_raw:
            code = ord(ch)
            if ch == "\ufffd" or (0xE000 <= code <= 0xF8FF and ch not in "\uf0b7\uf0a7\uf076"):
                pua_or_replacement += 1

        normalized = unicodedata.normalize("NFKC", page_raw)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = SOFT_HYPHEN_RE.sub(r"\1\2", normalized)
        normalized = BULLET_CHARS_RE.sub("- ", normalized)
        normalized = INLINE_BULLET_RE.sub(" - ", normalized)
        normalized = MULTI_SPACE_RE.sub(" ", normalized)
        reflowed = _reflow_pdf_lines(normalized).strip()

        if len(reflowed) < 30:
            empty_pages += 1
        if reflowed:
            cleaned_pages.append(reflowed)

    joined = MULTI_NEWLINE_RE.sub("\n\n", "\n\n".join(cleaned_pages)).strip()
    page_count = max(len(raw_pages), 1)
    if empty_pages > 0 and page_count > 1:
        warnings.append(
            f"{empty_pages} of {page_count} PDF pages had minimal selectable text "
            "(scanned pages require OCR)."
        )

    if total_chars > 0 and (pua_or_replacement / total_chars) > 0.005:
        warnings.append(
            "Detected replacement or custom-encoded glyphs in the PDF text layer; "
            "review preview text carefully."
        )

    alpha_tokens = [tok for tok in re.findall(r"[A-Za-z]+", joined)]
    if alpha_tokens:
        avg_len = sum(len(t) for t in alpha_tokens) / len(alpha_tokens)
        single_ratio = sum(1 for t in alpha_tokens if len(t) == 1) / len(alpha_tokens)
        very_long = sum(1 for t in alpha_tokens if len(t) >= 32)
        if avg_len > 14.0 or very_long >= 3:
            warnings.append(
                "Some PDF words appear concatenated without spaces; "
                "matches may miss merged tokens."
            )
        elif single_ratio > 0.30 and len(alpha_tokens) > 20:
            warnings.append(
                "Detected fragmented character spacing in PDF text extraction."
            )

    return joined, warnings


def _extract_txt(raw: bytes, filename: str) -> tuple[str, int, list[str]]:
    if b"\x00" in raw[:4096]:
        raise ExtractionError(f"'{filename}' appears to be a binary file, not plain text.")
    warnings: list[str] = []
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
        warnings.append("File was not valid UTF-8 and was decoded using Latin-1 fallback.")
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n").strip()
    return text, 1, warnings


def _extract_pdf(raw: bytes, filename: str) -> tuple[str, int, list[str]]:
    if not raw.startswith(b"%PDF-"):
        raise ExtractionError(f"'{filename}' is not a valid PDF document.")
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass and not doc.authenticate(""):
                raise ExtractionError(f"'{filename}' is password-protected and cannot be read.")
            page_count = len(doc)
            flags = pymupdf.TEXT_DEHYPHENATE | pymupdf.TEXT_MEDIABOX_CLIP
            raw_pages = [page.get_text("text", sort=True, flags=flags) for page in doc]
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Failed to read PDF '{filename}': {type(exc).__name__}") from exc

    cleaned, warnings = _clean_pdf_text(raw_pages)
    if not cleaned:
        raise ExtractionError(
            f"No selectable text found in '{filename}' (scanned image PDFs require OCR)."
        )
    return cleaned, page_count, warnings


def _extract_docx(raw: bytes, filename: str) -> tuple[str, int, list[str]]:
    if not raw.startswith(b"PK"):
        raise ExtractionError(f"'{filename}' is not a valid DOCX archive.")
    try:
        document = docx.Document(io.BytesIO(raw))
        parts: list[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
    except Exception as exc:
        raise ExtractionError(f"Failed to read DOCX '{filename}': {type(exc).__name__}") from exc

    extracted = unicodedata.normalize("NFKC", "\n".join(parts)).strip()
    if not extracted:
        raise ExtractionError(f"'{filename}' contains no readable text.")
    return extracted, 1, []


_EXTRACTORS = {
    "txt": _extract_txt,
    "pdf": _extract_pdf,
    "docx": _extract_docx,
}


def _quality_label(warnings: list[str]) -> str:
    if not warnings:
        return "good"
    severe = any("glyphs" in w or "scanned" in w or "concatenated" in w for w in warnings)
    return "poor" if severe and len(warnings) >= 2 else "degraded"


def extract_text_from_upload(
    file: FileStorage | None,
    *,
    allowed_extensions: Iterable[str] = ("txt", "pdf", "docx"),
    max_chars: int = 150_000,
    max_words: int = 25_000,
) -> ExtractionOutput:
    """Validate and extract text plus quality diagnostics from an uploaded file."""
    if file is None or not (file.filename or "").strip():
        raise ExtractionError("Both documents must be provided.")

    filename = Path(file.filename).name
    ext = Path(filename).suffix.lower().lstrip(".")
    allowed = {e.lower().lstrip(".") for e in allowed_extensions}
    if ext not in allowed:
        supported = ", ".join(f".{e}" for e in sorted(allowed))
        raise ExtractionError(f"Unsupported file type '.{ext or 'unknown'}'. Use {supported}.")

    raw = file.read()
    if not raw:
        raise ExtractionError(f"Uploaded file '{filename}' is empty.")

    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise ExtractionError(f"No extractor available for '.{ext}'.")

    raw_text, page_count, warnings = extractor(raw, filename)
    text, word_count = _apply_limits(
        raw_text,
        max_chars=max_chars,
        max_words=max_words,
        warnings=warnings,
    )
    if not text:
        raise ExtractionError(f"'{filename}' contains no readable text.")

    return ExtractionOutput(
        text=text,
        filename=filename,
        page_count=page_count,
        words_extracted=word_count,
        quality=_quality_label(warnings),
        warnings=warnings,
    )


def extract_text_from_paste(
    raw_text: str | None,
    label: str,
    *,
    max_chars: int = 150_000,
    max_words: int = 25_000,
) -> ExtractionOutput:
    """Validate and normalize directly pasted document text."""
    warnings: list[str] = []
    normalized = (
        unicodedata.normalize("NFKC", raw_text or "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )
    text, word_count = _apply_limits(
        normalized,
        max_chars=max_chars,
        max_words=max_words,
        warnings=warnings,
    )
    if not text:
        raise ExtractionError(f"'{label}' cannot be empty.")
    return ExtractionOutput(
        text=text,
        filename=label,
        page_count=1,
        words_extracted=word_count,
        quality=_quality_label(warnings),
        warnings=warnings,
    )
