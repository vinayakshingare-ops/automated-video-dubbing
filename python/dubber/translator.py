"""Batched and parallel segment translation into any user-specified target language."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, List, Optional
from deep_translator import GoogleTranslator
from .transcriber import TranscriptSegment

_BATCH_DELIMITER = "\n[[[SEG_SPLIT]]]\n"


@dataclass
class TranslatedSegment:
    index: int
    start: float
    end: float
    original_text: str
    translated_text: str


def _create_batches(
    segments: List[TranscriptSegment],
    max_batch_size: int = 20,
    max_chars: int = 3200,
) -> List[List[TranscriptSegment]]:
    """Group segments into size- and character-bounded batches."""
    batches: List[List[TranscriptSegment]] = []
    current: List[TranscriptSegment] = []
    current_chars = 0

    for seg in segments:
        seg_len = len(seg.text) + len(_BATCH_DELIMITER)
        if current and (len(current) >= max_batch_size or current_chars + seg_len > max_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(seg)
        current_chars += seg_len

    if current:
        batches.append(current)
    return batches


def _translate_single(text: str, target_lang: str) -> str:
    try:
        translator = GoogleTranslator(source="auto", target=target_lang)
        return (translator.translate(text) or text).strip()
    except Exception:
        return text


def _translate_batch(batch: List[TranscriptSegment], target_lang: str) -> List[TranslatedSegment]:
    """Translate a batch in one API call, falling back to per-item translation if delimiter splits."""
    if len(batch) == 1:
        seg = batch[0]
        return [
            TranslatedSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                original_text=seg.text,
                translated_text=_translate_single(seg.text, target_lang),
            )
        ]

    joined = _BATCH_DELIMITER.join(seg.text for seg in batch)
    try:
        translator = GoogleTranslator(source="auto", target=target_lang)
        translated_joined = translator.translate(joined) or ""
        parts = [p.strip() for p in translated_joined.split("[[[SEG_SPLIT]]]")]
        if len(parts) == len(batch):
            return [
                TranslatedSegment(
                    index=seg.index,
                    start=seg.start,
                    end=seg.end,
                    original_text=seg.text,
                    translated_text=parts[i] or seg.text,
                )
                for i, seg in enumerate(batch)
            ]
    except Exception:
        pass

    # Fallback: translate items in this small batch individually
    return [
        TranslatedSegment(
            index=seg.index,
            start=seg.start,
            end=seg.end,
            original_text=seg.text,
            translated_text=_translate_single(seg.text, target_lang),
        )
        for seg in batch
    ]


def translate_segments(
    segments: List[TranscriptSegment],
    source_lang: str,
    target_lang: str,
    max_workers: int = 4,
    batch_size: int = 20,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[TranslatedSegment]:
    """
    Translate timestamped segments into `target_lang` using batched parallel workers.
    """
    normalized_src = (source_lang or "auto").lower()
    normalized_tgt = target_lang.lower()

    if normalized_src == normalized_tgt:
        return [
            TranslatedSegment(
                index=s.index,
                start=s.start,
                end=s.end,
                original_text=s.text,
                translated_text=s.text,
            )
            for s in segments
        ]

    batches = _create_batches(segments, max_batch_size=batch_size)
    total_batches = len(batches)
    results_by_index: dict[int, TranslatedSegment] = {}
    completed_batches = 0

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, total_batches))) as pool:
        futures = {pool.submit(_translate_batch, b, normalized_tgt): b for b in batches}
        for fut in as_completed(futures):
            for item in fut.result():
                results_by_index[item.index] = item
            completed_batches += 1
            if progress_cb:
                progress_cb(
                    f"Translated batch {completed_batches}/{total_batches} ({len(results_by_index)}/{len(segments)} segments)"
                )

    return [results_by_index[s.index] for s in segments]
