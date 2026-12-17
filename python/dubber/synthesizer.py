"""Parallel speech synthesis enforcing a single consistent voice and per-segment logging."""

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
    engine_used: str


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
    consistent_voice: str,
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
        engine_used = ""

        async with semaphore:
            try:
                await primary_engine.synthesize(
                    text=text,
                    lang_config=lang_config,
                    out_path=out_path,
                    voice_override=consistent_voice,
                )
                engine_used = f"{primary_engine.name} ({consistent_voice})"
                print(f"[tts] Seg {seg.index:04d} -> {engine_used}", flush=True)
            except Exception as primary_err:
                if fallback_engine is not None and fallback_engine.name != primary_engine.name:
                    try:
                        await fallback_engine.synthesize(
                            text=text,
                            lang_config=lang_config,
                            out_path=out_path,
                            voice_override=consistent_voice,
                        )
                        engine_used = f"fallback:{fallback_engine.name} (lang={lang_config.gtts_lang})"
                        print(
                            f"[tts] Seg {seg.index:04d} -> {engine_used} [primary {primary_engine.name} err: {primary_err}]",
                            flush=True,
                        )
                    except Exception as fb_err:
                        print(
                            f"[warn] Seg {seg.index:04d} TTS failed ({primary_engine.name}: {primary_err}; {fallback_engine.name}: {fb_err})",
                            flush=True,
                        )
                else:
                    print(
                        f"[warn] Seg {seg.index:04d} TTS ({primary_engine.name}) failed: {primary_err}",
                        flush=True,
                    )

            if engine_used and out_path.exists() and out_path.stat().st_size > 0:
                duration = await asyncio.to_thread(_measure_duration, out_path)
                # Intelligent natural prosody rate adjustment if clip exceeds slot
                next_start = segments[pos + 1].start if pos + 1 < total else seg.end
                slot_dur = max(0.5, next_start - seg.start)
                if (
                    primary_engine.name == "edge"
                    and engine_used.startswith("edge")
                    and duration > slot_dur * 1.15
                ):
                    needed_pct = min(20, max(8, int(((duration / slot_dur) - 1.0) * 100)))
                    try:
                        await primary_engine.synthesize(
                            text=text,
                            lang_config=lang_config,
                            out_path=out_path,
                            voice_override=consistent_voice,
                            rate=f"+{needed_pct}%",
                        )
                        duration = await asyncio.to_thread(_measure_duration, out_path)
                    except Exception:
                        pass

                results[pos] = SynthesizedSegment(
                    index=seg.index,
                    start=seg.start,
                    end=seg.end,
                    audio_path=out_path,
                    duration=duration,
                    text=text,
                    engine_used=engine_used,
                )

        completed += 1
        if progress_cb and (completed % 10 == 0 or completed == total):
            progress_cb(
                f"Synthesized {completed}/{total} segments (voice={consistent_voice})"
            )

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
    concurrency: int = 8,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[SynthesizedSegment]:
    """
    Synthesize all translated segments in parallel using a single consistent voice
    (`voice_override` or `lang_config.default_voice`) and strict target-language fallback.
    """
    tts_dir.mkdir(parents=True, exist_ok=True)
    chosen_name = "gtts" if prefer_gtts else engine_name
    primary = TTSRegistry.get(chosen_name)
    fallback = TTSRegistry.get(fallback_engine_name) if fallback_engine_name else None
    consistent_voice = voice_override or lang_config.default_voice

    return asyncio.run(
        _synthesize_all_async(
            segments=segments,
            lang_config=lang_config,
            tts_dir=tts_dir,
            primary_engine=primary,
            fallback_engine=fallback,
            consistent_voice=consistent_voice,
            concurrency=concurrency,
            progress_cb=progress_cb,
        )
    )
