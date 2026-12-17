"""Parallel multi-speaker speech synthesis with pronunciation correction."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Dict, List, Optional
from pydub import AudioSegment
from .config import LanguageConfig
from .pronunciation_dictionary import apply_pronunciation_corrections
from .speaker_detection import SpeakerProfile
from .timestamp_sync import shorten_english_naturally
from .translator import TranslatedSegment
from .tts_engines import TTSEngine, TTSRegistry


@dataclass
class SynthesizedSegment:
    index: int
    start: float
    end: float
    audio_path: Path
    duration: float
    text: str
    engine_used: str
    speaker: str = "speaker_0"
    voice: str = "en-IN-NeerjaNeural"


def _has_speakable_text(text: str) -> bool:
    """Return True if text contains at least one alphanumeric/letter character."""
    return bool(re.search(r"[^\W_]", text, flags=re.UNICODE))


def _measure_duration(audio_path: Path) -> float:
    with open(audio_path, "rb") as fh:
        fmt = audio_path.suffix.lstrip(".").lower() or "mp3"
        audio = AudioSegment.from_file(fh, format=fmt)
    return len(audio) / 1000.0


def _deduplicate_for_tts(segments: List[TranslatedSegment]) -> List[TranslatedSegment]:
    """Prevent duplicate TTS generation for identical indices or identical time intervals."""
    seen_keys = set()
    unique: List[TranslatedSegment] = []
    for seg in segments:
        key = (round(seg.start, 2), round(seg.end, 2), seg.translated_text.strip().lower())
        if seg.index in seen_keys or key in seen_keys:
            continue
        seen_keys.add(seg.index)
        seen_keys.add(key)
        unique.append(seg)
    return unique


async def _synthesize_all_async(
    segments: List[TranslatedSegment],
    lang_config: LanguageConfig,
    tts_dir: Path,
    primary_engine: TTSEngine,
    fallback_engine: Optional[TTSEngine],
    speaker_ids: List[str],
    speaker_profiles: Dict[str, SpeakerProfile],
    default_voice: str,
    tts_rate: str,
    tts_pitch: str,
    concurrency: int,
    progress_cb: Optional[Callable[[str], None]],
) -> List[SynthesizedSegment]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    total = len(segments)
    completed = 0
    results: List[Optional[SynthesizedSegment]] = [None] * total

    async def process_one(pos: int, seg: TranslatedSegment) -> None:
        nonlocal completed
        raw_text = (seg.translated_text or "").strip()
        if not raw_text or not _has_speakable_text(raw_text):
            completed += 1
            return

        spk_id = speaker_ids[pos] if pos < len(speaker_ids) else "speaker_0"
        profile = speaker_profiles.get(spk_id)
        seg_voice = profile.voice if profile else default_voice
        tts_text = apply_pronunciation_corrections(raw_text, voice=seg_voice)

        ext = "wav" if primary_engine.name in ("omnivoice", "kokoro") else "mp3"
        out_path = tts_dir / f"seg_{seg.index:04d}.{ext}"
        engine_used = ""

        async with semaphore:
            try:
                await primary_engine.synthesize(
                    text=tts_text,
                    lang_config=lang_config,
                    out_path=out_path,
                    voice_override=seg_voice,
                    rate=tts_rate,
                    pitch=tts_pitch,
                )
                engine_used = f"{primary_engine.name} ({seg_voice})"
            except Exception as primary_err:
                if fallback_engine is not None and fallback_engine.name != primary_engine.name:
                    try:
                        await fallback_engine.synthesize(
                            text=tts_text,
                            lang_config=lang_config,
                            out_path=out_path,
                            voice_override=seg_voice,
                        )
                        engine_used = f"fallback:{fallback_engine.name} (lang={lang_config.gtts_lang})"
                    except Exception as fb_err:
                        print(
                            f"[warn] Seg {seg.index:04d} TTS failed ({primary_engine.name}: {primary_err}; {fallback_engine.name}: {fb_err})",
                            flush=True,
                        )
                else:
                    msg = f"Seg {seg.index:04d} TTS ({primary_engine.name}) failed: {primary_err}"
                    print(f"[error] {msg}", flush=True)
                    if primary_engine.name == "omnivoice":
                        raise RuntimeError(msg) from primary_err

            if engine_used and out_path.exists() and out_path.stat().st_size > 0:
                duration = await asyncio.to_thread(_measure_duration, out_path)
                next_start = segments[pos + 1].start if pos + 1 < total else seg.end
                slot_dur = max(0.5, next_start - seg.start)
                if (
                    primary_engine.name in ("edge", "kokoro")
                    and engine_used.startswith(primary_engine.name)
                    and duration > slot_dur * 1.22
                    and lang_config.code == "en"
                ):
                    shortened = shorten_english_naturally(tts_text)
                    if shortened != tts_text:
                        try:
                            await primary_engine.synthesize(
                                text=shortened,
                                lang_config=lang_config,
                                out_path=out_path,
                                voice_override=seg_voice,
                            )
                            tts_text = shortened
                            duration = await asyncio.to_thread(_measure_duration, out_path)
                        except Exception:
                            pass

                if (
                    primary_engine.name in ("edge", "kokoro")
                    and engine_used.startswith(primary_engine.name)
                    and duration > slot_dur * 1.12
                ):
                    needed_pct = min(20, max(8, int(((duration / slot_dur) - 1.0) * 100)))
                    try:
                        await primary_engine.synthesize(
                            text=tts_text,
                            lang_config=lang_config,
                            out_path=out_path,
                            voice_override=seg_voice,
                            rate=f"+{needed_pct}%",
                            pitch=tts_pitch,
                        )
                        duration = await asyncio.to_thread(_measure_duration, out_path)
                    except Exception:
                        pass

                print(f"[tts] Seg {seg.index:04d} [{spk_id}] -> {engine_used}", flush=True)
                results[pos] = SynthesizedSegment(
                    index=seg.index,
                    start=seg.start,
                    end=seg.end,
                    audio_path=out_path,
                    duration=duration,
                    text=tts_text,
                    engine_used=engine_used,
                    speaker=spk_id,
                    voice=seg_voice,
                )

        completed += 1
        if progress_cb and (completed % 10 == 0 or completed == total):
            progress_cb(f"Synthesized {completed}/{total} segments")

    await asyncio.gather(*(process_one(i, s) for i, s in enumerate(segments)))
    return [r for r in results if r is not None]


def synthesize_segments(
    segments: List[TranslatedSegment],
    lang_config: LanguageConfig,
    tts_dir: Path,
    engine_name: str = "edge",
    fallback_engine_name: Optional[str] = None,
    voice_override: Optional[str] = None,
    speaker_ids: Optional[List[str]] = None,
    speaker_profiles: Optional[Dict[str, SpeakerProfile]] = None,
    tts_rate: str = "+2%",
    tts_pitch: str = "+1Hz",
    prefer_gtts: bool = False,
    concurrency: int = 8,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[SynthesizedSegment]:
    """
    Synthesize translated segments in parallel with speaker-specific voices and
    pronunciation corrections. Falls back from omnivoice->kokoro and kokoro->edge
    instead of falling straight to robotic gTTS.
    """
    tts_dir.mkdir(parents=True, exist_ok=True)
    deduped_segments = _deduplicate_for_tts(segments)
    chosen_name = "gtts" if prefer_gtts else engine_name
    primary = TTSRegistry.get(chosen_name)

    if chosen_name == "omnivoice":
        primary.check_health()

    if fallback_engine_name:
        fb_name = fallback_engine_name
    elif chosen_name == "omnivoice":
        # Never silently fall back to gTTS/other voices when OmniVoice is requested.
        fb_name = None
    elif chosen_name == "kokoro":
        fb_name = "edge"
    else:
        fb_name = "gtts"

    effective_concurrency = min(concurrency, 2) if chosen_name == "omnivoice" else concurrency

    fallback = TTSRegistry.get(fb_name) if fb_name else None
    default_voice = voice_override or lang_config.default_voice

    return asyncio.run(
        _synthesize_all_async(
            segments=deduped_segments,
            lang_config=lang_config,
            tts_dir=tts_dir,
            primary_engine=primary,
            fallback_engine=fallback,
            speaker_ids=speaker_ids or ["speaker_0"] * len(deduped_segments),
            speaker_profiles=speaker_profiles or {},
            default_voice=default_voice,
            tts_rate=tts_rate,
            tts_pitch=tts_pitch,
            concurrency=effective_concurrency,
            progress_cb=progress_cb,
        )
    )
