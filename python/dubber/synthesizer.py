"""Natural-sounding speech synthesis using Edge-TTS with retries and gTTS fallback."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Callable, List, Optional
import edge_tts
from gtts import gTTS
from pydub import AudioSegment
from .config import LanguageConfig
from .translator import TranslatedSegment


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


async def _synthesize_edge_tts_with_retry(
    text: str,
    voice: str,
    out_path: Path,
    retries: int = 3,
) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            communicate = edge_tts.Communicate(text=text, voice=voice)
            await communicate.save(str(out_path))
            if out_path.exists() and out_path.stat().st_size > 0:
                return
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(0.5 * (2 ** attempt))
    if last_err:
        raise last_err


def _synthesize_gtts_with_retry(
    text: str,
    lang_code: str,
    out_path: Path,
    retries: int = 3,
) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            tts = gTTS(text=text, lang=lang_code, slow=False)
            tts.save(str(out_path))
            if out_path.exists() and out_path.stat().st_size > 0:
                return
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (2 ** attempt))
    if last_err:
        raise last_err


def _measure_duration(audio_path: Path) -> float:
    audio = AudioSegment.from_file(str(audio_path))
    return len(audio) / 1000.0


async def _synthesize_all_async(
    segments: List[TranslatedSegment],
    lang_config: LanguageConfig,
    tts_dir: Path,
    voice: str,
    prefer_gtts: bool,
    progress_cb: Optional[Callable[[str], None]],
) -> List[SynthesizedSegment]:
    semaphore = asyncio.Semaphore(4)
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
            if prefer_gtts:
                try:
                    await asyncio.to_thread(
                        _synthesize_gtts_with_retry, text, lang_config.gtts_lang, out_path
                    )
                    success = True
                except Exception as exc:
                    print(f"[warn] gTTS failed for segment {seg.index}: {exc}", flush=True)
            else:
                try:
                    await _synthesize_edge_tts_with_retry(text, voice, out_path)
                    success = True
                except Exception:
                    try:
                        await asyncio.to_thread(
                            _synthesize_gtts_with_retry, text, lang_config.gtts_lang, out_path
                        )
                        success = True
                    except Exception as exc:
                        print(
                            f"[warn] Both Edge-TTS and gTTS failed for segment {seg.index}: {exc}",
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
            progress_cb(f"Synthesized speech for {completed}/{total} segments")

    await asyncio.gather(*(process_one(i, s) for i, s in enumerate(segments)))
    return [r for r in results if r is not None]


def synthesize_segments(
    segments: List[TranslatedSegment],
    lang_config: LanguageConfig,
    tts_dir: Path,
    voice_override: Optional[str] = None,
    prefer_gtts: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> List[SynthesizedSegment]:
    """
    Synthesize each translated segment to an MP3 file.

    Uses Edge-TTS neural voices with bounded concurrency and retries by default,
    falling back to gTTS automatically if Edge-TTS fails.
    """
    tts_dir.mkdir(parents=True, exist_ok=True)
    voice = voice_override or lang_config.default_voice
    return asyncio.run(
        _synthesize_all_async(
            segments=segments,
            lang_config=lang_config,
            tts_dir=tts_dir,
            voice=voice,
            prefer_gtts=prefer_gtts,
            progress_cb=progress_cb,
        )
    )
