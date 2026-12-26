"""Pure text segmentation planning shared by frontends (CLI, WebUI, server).

No model inference happens here: frontends own how they schedule synthesis and
whether they write output incrementally or return the full waveform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .frontend.tokenizer.text_splitter import split_text_segments

MAX_SEGMENT_CHARS = 75


@dataclass(frozen=True)
class SegmentPlan:
    text: str
    boundary_kind: str
    pause_samples: int


def plan_segments(
    text: str,
    *,
    max_chars: int = MAX_SEGMENT_CHARS,
    language: str = "zh",
    sample_rate: int = 44100,
    sentence_pause: float = 0.2,
    clause_pause: float = 0.1,
) -> list[SegmentPlan]:
    """Split text into hard-capped segments with trailing pause lengths."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    if max_chars < 1 or max_chars > MAX_SEGMENT_CHARS:
        raise ValueError(f"max_chars must be in 1..{MAX_SEGMENT_CHARS} to bound inference memory")
    for kind, seconds in (("sentence", sentence_pause), ("clause", clause_pause)):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"{kind}_pause must be a finite, nonnegative duration in seconds")
    chunks = split_text_segments(text, max_chars=max_chars, language=language)
    plans = []
    for index, chunk in enumerate(chunks):
        if index + 1 < len(chunks):
            seconds = sentence_pause if chunk.boundary_kind == "sentence" else (
                clause_pause if chunk.boundary_kind == "clause" else 0.0
            )
            pause = round(seconds * sample_rate)
        else:
            pause = 0
        plans.append(SegmentPlan(chunk.text, chunk.boundary_kind, pause))
    return plans
