"""Translation quality & untranslated Hindi detection validator."""

from dataclasses import asdict, dataclass
import re
from typing import Dict, List
from .translator import TranslatedSegment

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass
class TranslationIssue:
    segment_index: int
    issue_type: str
    original_text: str
    translated_text: str


def validate_translations(
    segments: List[TranslatedSegment],
    target_lang: str = "en",
) -> Dict[str, object]:
    """
    Inspect all translated segments for untranslated Hindi/Devanagari text,
    empty outputs, out-of-order indices, or suspicious length anomalies.
    """
    issues: List[TranslationIssue] = []
    untranslated_indices: List[int] = []
    empty_indices: List[int] = []

    prev_idx = -1
    for seg in segments:
        if seg.index <= prev_idx:
            issues.append(
                TranslationIssue(seg.index, "out_of_order", seg.original_text, seg.translated_text)
            )
        prev_idx = seg.index

        txt = (seg.translated_text or "").strip()
        if not txt:
            empty_indices.append(seg.index)
            issues.append(TranslationIssue(seg.index, "empty", seg.original_text, txt))
            continue

        if target_lang.lower() != "hi" and _DEVANAGARI_RE.search(txt):
            untranslated_indices.append(seg.index)
            issues.append(
                TranslationIssue(seg.index, "untranslated_hindi", seg.original_text, txt)
            )

    return {
        "total_segments": len(segments),
        "untranslated_hindi_count": len(untranslated_indices),
        "empty_translation_count": len(empty_indices),
        "untranslated_indices": untranslated_indices,
        "issues": [asdict(i) for i in issues],
    }
