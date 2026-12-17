"""Parallel speech synthesis using the pluggable TTSRegistry with fallback support."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, List, Optional
from pydub import AudioSegment
from .config import LanguageConfig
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


def _has_speakable_text(text: str) -> bool:
    """Return True if text contains at least one alphanumeric/letter character."""
    return bool(re.search(r"[^\W_]", text, flags=re.UNICODE))


def _measure_duration(audio_path: Path) -> float:
    audio = AudioSegment.from_file(str(audio_path))
    return len(audio) / 1000.0


async def _synthesize_all_async(
    segments: List[TranslatedSegment],
    lang_config: LanguageConfig,
    tts_dir: Path,
    primary_engine: TTSEngine,
    fallback_engine: Optional[TTSEngine],
    voice_override: Optional[str],
    concurrency: int,
    progress_cb: Optional[Callable[[str], None]],
) -> List[SynthesizedSegment]:
    semaphore = asyncio.Semaphore(max(1, concurrency))
    total = len(segments)
    completed = 0
    results: List[Optional[SynthesizedSegment]] = [None] * total

    async def process_one(pos: int, seg: TranslatedSegment) -> None:
        nonlocal completed
        text = (seg.translated_text or "").strip()
        if not text or not _has_speakable_text(text):
            completed += 1
            return

        out_path = tts_dir / f"seg_{seg.index:04d}.mp3"

        async with semaphore:
            success = False
            try:
                await primary_engine.synthesize(
                    text=text,
                    lang_config=lang_config,
                    out_path=out_path,
                    voice_override=voice_override,
                )
                success = True
            except Exception as primary_err:
                if fallback_engine is not None and fallback_engine.name != primary_engine.name:
                    try:
                        await fallback_engine.synthesize(
                            text=text,
                            lang_config=lang_config,
                            out_path=out_path,
                            voice_override=voice_override,
                        )
                        success = True
                    except Exception as fb_err:
                        print(
                            f"[warn] TTS failed for segment {seg.index} ({primary_engine.name}: {primary_err}; {fallback_engine.name}: {fb_err})",
                            flush=True,
                        )
                else:
                    print(
                        f"[warn] TTS ({primary_engine.name}) failed for segment {seg.index}: {primary_err}",
                        flush=True,
                    )

            if success and out_path.exists() and out_path.stat().st_size > 0:
                duration = await asyncio.to_thread(_measure_duration, out_path)
                results[pos] = SynthesizedSegment(
                    index=seg.index,
                    start=seg.start,
                    end=seg.end,
                    audio_path=out_path,
                    duration=duration,
                    text=text,
                )

        completed += 1
        if progress_cb and (completed % 10 == 0 or completed == total):
            progress_cb(f"Synthesized speech for {completed}/{total} segments ({primary_engine.name})")

    await asyncio.gather(*(process_one(i, s) for i, s in enumerate(segments)))
    return [r for r in results if r is not None]


def synthesize_segments(
    segments: List[TranslatedSegment],
    lang_config: LanguageConfig,
    tts_dir: Path,
    engine_name: str = "edge",
    fallback_engine_name: str = "gtts",
    voice_override: Optional[str] = None,
    prefer_gtts: bool = False,
    concurrency: int = 6,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[SynthesizedSegment]:
    """
    Synthesize each translated segment in parallel using a pluggable TTS engine.
    """
    tts_dir.mkdir(parents=True, exist_ok=True)
    chosen_name = "gtts" if prefer_gtts else engine_name
    primary = TTSRegistry.get(chosen_name)
    fallback = TTSRegistry.get(fallback_engine_name) if fallback_engine_name else None

    return asyncio.run(
        _synthesize_all_async(
            segments=segments,
            lang_config=lang_config,
            tts_dir=tts_dir,
            primary_engine=primary,
            fallback_engine=fallback,
            voice_override=voice_override,
            concurrency=concurrency,
            progress_cb=progress_cb,
        )
    )
