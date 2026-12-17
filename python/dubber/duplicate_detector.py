"""Duplicate detection and logging across transcription, translation, and TTS."""

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import re
from typing import Dict, List, Tuple


@dataclass
class DuplicateEvent:
    stage: str
    segment_index: int
    reason: str
    original_text: str
    cleaned_text: str


class DuplicateTracker:
    """Tracks and logs every processing-induced duplicate detected and corrected."""

    def __init__(self) -> None:
        self.events: List[DuplicateEvent] = []

    def record(
        self,
        stage: str,
        segment_index: int,
        reason: str,
        original_text: str,
        cleaned_text: str,
    ) -> None:
        self.events.append(
            DuplicateEvent(
                stage=stage,
                segment_index=segment_index,
                reason=reason,
                original_text=original_text,
                cleaned_text=cleaned_text,
            )
        )

    def to_report(self) -> Dict[str, object]:
        return {
            "total_duplicates_corrected": len(self.events),
            "events": [asdict(e) for e in self.events],
        }


def clean_processing_phrase_loops(text: str) -> Tuple[str, bool]:
    """
    Remove processing-induced multi-word loops (3+ word phrases repeated
    immediately) while preserving natural 1-2 word conversational emphasis
    (e.g., 'no no', 'haan haan', 'very very').
    """
    words = text.split()
    if len(words) < 6:
        return text, False

    changed = False
    for n in range(min(8, len(words) // 2), 2, -1):
        i = 0
        out: List[str] = []
        while i < len(words):
            phrase = words[i : i + n]
            out.extend(phrase)
            i += n
            while i + n <= len(words) and [w.lower() for w in words[i : i + n]] == [w.lower() for w in phrase]:
                changed = True
                i += n
        words = out

    return " ".join(words), changed


def is_overlapping_duplicate(
    text: str,
    start: float,
    end: float,
    prev_text: str,
    prev_end: float,
) -> Tuple[bool, float]:
    """
    Check if a segment is a chunk-boundary or Whisper duplicate of the previous segment.
    Returns (is_duplicate, similarity_score).
    """
    if not prev_text:
        return False, 0.0
    norm = re.sub(r"\s+", " ", text.lower().strip())
    prev_norm = re.sub(r"\s+", " ", prev_text.lower().strip())
    sim = SequenceMatcher(None, norm, prev_norm).ratio()

    if (norm == prev_norm or sim >= 0.88) and len(norm) > 8:
        return True, sim
    if start < prev_end - 0.05 and sim >= 0.72:
        return True, sim
    return False, sim
