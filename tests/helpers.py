"""Shared deterministic test doubles for DraftDiff unit and API tests."""

from __future__ import annotations

import re
import zlib
from typing import Any

import numpy as np


class DeterministicTestEncoder:
    """Fast local embedding stub mapping text to 256-D hashed word vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, sentences: list[str] | str, **_kwargs: Any) -> np.ndarray:
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        self.calls.append(items)
        vectors = np.zeros((len(items), 256), dtype=np.float32)
        for row_idx, text in enumerate(items):
            words = re.findall(r"[a-z0-9]{2,}", text.lower())
            if not words:
                continue
            for word in words:
                bucket = zlib.crc32(word.encode("utf-8")) % 256
                vectors[row_idx, bucket] += 1.0
        return vectors
