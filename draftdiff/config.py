"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration settings for DraftDiff."""

    api_version: str = "2.0"
    brand_name: str = "DraftDiff — Document Comparison Workbench"
    disclaimer: str = (
        "Text overlap is not proof of unauthorized copying. Review the matched passages."
    )
    max_content_length: int = 10 * 1024 * 1024
    max_words: int = 25_000
    allowed_extensions: frozenset[str] = frozenset({"txt", "pdf", "docx"})
    max_text_chars: int = 150_000
    preview_char_limit: int = 100_000
    common_words_limit: int = 1_000
    model_name: str = "all-MiniLM-L6-v2"
    min_sentence_tokens: int = 8
    semantic_chunk_words: int = 90
    semantic_chunk_stride: int = 70
    semantic_alignment_threshold: float = 0.72
    result_ttl_seconds: int = 1800
    result_max_items: int = 64
    sweeper_interval_seconds: int = 60

    @classmethod
    def from_env(cls) -> AppConfig:
        """Build configuration from environment variables with safe defaults."""
        max_mb = int(os.environ.get("DRAFTDIFF_MAX_UPLOAD_MB", "10"))
        max_words = int(os.environ.get("DRAFTDIFF_MAX_WORDS", "25000"))
        ttl = int(os.environ.get("DRAFTDIFF_RESULT_TTL", "1800"))
        max_items = int(os.environ.get("DRAFTDIFF_RESULT_MAX_ITEMS", "64"))
        sweeper = int(os.environ.get("DRAFTDIFF_SWEEPER_INTERVAL", "60"))
        model_name = os.environ.get("DRAFTDIFF_MODEL_NAME", "all-MiniLM-L6-v2").strip()
        return cls(
            max_content_length=max(1, max_mb) * 1024 * 1024,
            max_words=max(500, max_words),
            model_name=model_name or "all-MiniLM-L6-v2",
            result_ttl_seconds=max(60, ttl),
            result_max_items=max(8, max_items),
            sweeper_interval_seconds=max(10, sweeper),
        )
