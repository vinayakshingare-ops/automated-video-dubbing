"""Dynamic segment translation into any user-specified target language."""

from dataclasses import dataclass
from typing import Callable, List, Optional
from deep_translator import GoogleTranslator
from .transcriber import TranscriptSegment


@dataclass
class TranslatedSegment:
    index: int
    start: float
    end: float
    original_text: str
    translated_text: str


def translate_segments(
    segments: List[TranscriptSegment],
    source_lang: str,
    target_lang: str,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[TranslatedSegment]:
    """
    Translate each timestamped transcript segment into `target_lang`.

    If `source_lang` already matches `target_lang`, skips translation and preserves text.
    """
    normalized_src = (source_lang or "auto").lower()
    normalized_tgt = target_lang.lower()

    translator = GoogleTranslator(source="auto", target=normalized_tgt)
    translated: List[TranslatedSegment] = []
    total = len(segments)

    for i, seg in enumerate(segments, start=1):
        if normalized_src == normalized_tgt:
            out_text = seg.text
        else:
            try:
                out_text = translator.translate(seg.text) or seg.text
            except Exception:
                # Fallback to original text on transient translation errors
                out_text = seg.text

        translated.append(
            TranslatedSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                original_text=seg.text,
                translated_text=out_text.strip(),
            )
        )

        if progress_cb and (i % 5 == 0 or i == total):
            progress_cb(f"Translated {i}/{total} segments into '{target_lang}'")

    return translated
