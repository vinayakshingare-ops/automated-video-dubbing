"""Strict batched & parallel segment translation with Devanagari/empty validation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import re
import threading
import time
from typing import Callable, List, Optional
from deep_translator import GoogleTranslator, MyMemoryTranslator
from .transcriber import TranscriptSegment

_BATCH_DELIMITER = "\n[[[SEG_SPLIT]]]\n"
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_RATE_LOCK = threading.Lock()
_LAST_REQ_TIME = 0.0
_OFFLINE_MT_LOCK = threading.Lock()
_OFFLINE_MT = None
_ONLINE_COOLDOWN_UNTIL = 0.0


def _get_offline_hi_en():
    """Lazy-load cached local Helsinki-NLP/opus-mt-hi-en model (zero rate limits)."""
    global _OFFLINE_MT
    with _OFFLINE_MT_LOCK:
        if _OFFLINE_MT is None:
            from transformers import MarianMTModel, MarianTokenizer

            model_id = "Helsinki-NLP/opus-mt-hi-en"
            try:
                tok = MarianTokenizer.from_pretrained(model_id, local_files_only=True)
                mod = MarianMTModel.from_pretrained(model_id, local_files_only=True)
            except Exception:
                tok = MarianTokenizer.from_pretrained(model_id)
                mod = MarianMTModel.from_pretrained(model_id)
            _OFFLINE_MT = (tok, mod)
        return _OFFLINE_MT


def _translate_offline_hi_en(text: str) -> str:
    tok, mod = _get_offline_hi_en()
    with _OFFLINE_MT_LOCK:
        inputs = tok([text], return_tensors="pt", padding=True, truncation=True, max_length=256)
        out = mod.generate(**inputs, max_new_tokens=128)
        return tok.decode(out[0], skip_special_tokens=True).strip()

_MYMEMORY_LANG_MAP = {
    "hi": "hi-IN",
    "en": "en-US",
    "es": "es-ES",
    "fr": "fr-FR",
    "de": "de-DE",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "pt": "pt-BR",
    "it": "it-IT",
    "zh-cn": "zh-CN",
    "ar": "ar-SA",
    "ru": "ru-RU",
}


def _to_mymemory_code(code: str) -> str:
    return _MYMEMORY_LANG_MAP.get(code.lower(), code)


def _throttle(min_interval_sec: float = 0.35) -> None:
    """Ensure translation requests stay safely under Google's 5 req/sec limit."""
    global _LAST_REQ_TIME
    with _RATE_LOCK:
        now = time.monotonic()
        wait = min_interval_sec - (now - _LAST_REQ_TIME)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQ_TIME = time.monotonic()


@dataclass
class TranslatedSegment:
    index: int
    start: float
    end: float
    original_text: str
    translated_text: str


def _contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def _clean_for_tts(text: str) -> str:
    """Normalize whitespace/punctuation and collapse repeated phrase loops for natural TTS."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    # Collapse immediately repeated sentences (e.g., "Hello there. Hello there.")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    deduped: List[str] = []
    for sent in sentences:
        if not deduped or sent.lower() != deduped[-1].lower():
            deduped.append(sent)
    return " ".join(deduped) if deduped else cleaned


def _is_valid_translation(translated: str, target_lang: str) -> bool:
    cleaned = (translated or "").strip()
    if not cleaned:
        return False
    if target_lang.lower() != "hi" and _contains_devanagari(cleaned):
        return False
    # Reject corrupted/hallucinated repetition (e.g., same word repeated >6 times)
    words = cleaned.lower().split()
    if len(words) >= 8 and len(set(words)) <= max(2, len(words) // 4):
        return False
    return True


def _create_batches(
    segments: List[TranscriptSegment],
    max_batch_size: int = 16,
    max_chars: int = 3000,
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


def _translate_single_strict(
    text: str,
    source_lang: str,
    target_lang: str,
    retries: int = 3,
) -> str:
    """
    Strictly translate a single segment with retries.
    Tries explicit `source_lang` first (e.g., 'hi'), then 'auto' if needed.
    Raises RuntimeError if all attempts produce empty or Devanagari output.
    """
    src_candidates = [source_lang] if source_lang and source_lang != "auto" else ["hi", "auto"]
    if "auto" not in src_candidates:
        src_candidates.append("auto")

    global _ONLINE_COOLDOWN_UNTIL
    if target_lang.lower() == "en" and time.monotonic() < _ONLINE_COOLDOWN_UNTIL:
        out = _translate_offline_hi_en(text)
        if _is_valid_translation(out, target_lang):
            return _clean_for_tts(out)

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        src = src_candidates[min(attempt, len(src_candidates) - 1)]
        try:
            _throttle()
            translator = GoogleTranslator(source=src, target=target_lang)
            out = (translator.translate(text) or "").strip()
            if _is_valid_translation(out, target_lang):
                return _clean_for_tts(out)
        except Exception as exc:
            last_err = exc
            if "too many requests" in str(exc).lower():
                _ONLINE_COOLDOWN_UNTIL = time.monotonic() + 120.0
                break
            # Fallback to MyMemoryTranslator if Google rate-limits
            if src != "auto":
                try:
                    _throttle()
                    mm = MyMemoryTranslator(
                        source=_to_mymemory_code(src),
                        target=_to_mymemory_code(target_lang),
                    )
                    out = (mm.translate(text) or "").strip()
                    if _is_valid_translation(out, target_lang):
                        return out
                except Exception:
                    pass
        time.sleep(1.0 * (2 ** attempt))

    # Final zero-rate-limit offline neural MT fallback for Hindi -> English
    if target_lang.lower() == "en":
        try:
            out = _translate_offline_hi_en(text)
            if _is_valid_translation(out, target_lang):
                return _clean_for_tts(out)
        except Exception as offline_exc:
            last_err = offline_exc

    raise RuntimeError(
        f"Strict translation failed for segment '{text[:60]}' -> '{target_lang}': {last_err or 'returned empty or untranslated Devanagari'}"
    )


def _translate_batch(
    batch: List[TranscriptSegment],
    source_lang: str,
    target_lang: str,
    retries: int = 2,
) -> List[TranslatedSegment]:
    """Translate a batch in one call with strict validation and per-item fallback."""
    if len(batch) > 1:
        joined = _BATCH_DELIMITER.join(seg.text for seg in batch)
        src = source_lang if (source_lang and source_lang != "auto") else "hi"
        for attempt in range(retries):
            try:
                _throttle()
                translator = GoogleTranslator(source=src, target=target_lang)
                translated_joined = translator.translate(joined) or ""
                parts = [p.strip() for p in translated_joined.split("[[[SEG_SPLIT]]]")]
                if len(parts) == len(batch) and all(
                    _is_valid_translation(p, target_lang) for p in parts
                ):
                    return [
                        TranslatedSegment(
                            index=seg.index,
                            start=seg.start,
                            end=seg.end,
                            original_text=seg.text,
                            translated_text=_clean_for_tts(parts[i]),
                        )
                        for i, seg in enumerate(batch)
                    ]
            except Exception:
                pass
            time.sleep(0.4 * (2 ** attempt))

    # Strict per-segment translation fallback (never returns raw Hindi)
    return [
        TranslatedSegment(
            index=seg.index,
            start=seg.start,
            end=seg.end,
            original_text=seg.text,
            translated_text=_translate_single_strict(seg.text, source_lang, target_lang),
        )
        for seg in batch
    ]


def translate_segments(
    segments: List[TranscriptSegment],
    source_lang: str,
    target_lang: str = "en",
    max_workers: int = 4,
    batch_size: int = 16,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[TranslatedSegment]:
    """
    Strictly translate every transcribed segment into `target_lang` using batched
    parallel workers. Never skips or passes through untranslated Hindi text.
    """
    normalized_src = (source_lang or "hi").lower()
    normalized_tgt = (target_lang or "en").lower()

    # Optional IndicTrans2 routing for Indic -> English when IndicTransToolkit is installed
    if normalized_tgt == "en":
        try:
            from . import indic_translate

            if indic_translate.is_indic(normalized_src):
                flores = indic_translate.WHISPER_TO_FLORES[normalized_src]
                out_texts = indic_translate.translate_batch([s.text for s in segments], flores)
                if len(out_texts) == len(segments) and all(_is_valid_translation(t, "en") for t in out_texts):
                    if progress_cb:
                        progress_cb(f"Translated {len(segments)} segments via IndicTrans2 ({flores})")
                    return [
                        TranslatedSegment(
                            index=s.index,
                            start=s.start,
                            end=s.end,
                            original_text=s.text,
                            translated_text=_clean_for_tts(out_texts[i]),
                        )
                        for i, s in enumerate(segments)
                    ]
        except Exception:
            pass

    batches = _create_batches(segments, max_batch_size=batch_size)
    total_batches = len(batches)
    results_by_index: dict[int, TranslatedSegment] = {}
    completed_batches = 0

    with ThreadPoolExecutor(max_workers=min(2, max_workers, max(1, total_batches))) as pool:
        future_map = {
            pool.submit(_translate_batch, b, normalized_src, normalized_tgt): b
            for b in batches
        }
        for fut in as_completed(future_map):
            batch_out = fut.result()
            for item in batch_out:
                if not _is_valid_translation(item.translated_text, normalized_tgt):
                    raise RuntimeError(
                        f"Validation failed for segment {item.index}: '{item.translated_text}'"
                    )
                results_by_index[item.index] = item

            completed_batches += 1
            if progress_cb and batch_out:
                sample = batch_out[0]
                src_preview = sample.original_text[:45].replace("\n", " ")
                tgt_preview = sample.translated_text[:45].replace("\n", " ")
                progress_cb(
                    f"Batch {completed_batches}/{total_batches} ({len(results_by_index)}/{len(segments)} segs) | Preview: \"{src_preview}\" -> \"{tgt_preview}\""
                )

    return [results_by_index[s.index] for s in segments]
