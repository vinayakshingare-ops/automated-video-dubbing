"""Natural-sounding speech synthesis using Edge-TTS with gTTS fallback."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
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


async def _synthesize_edge_tts(text: str, voice: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_path))


def _synthesize_gtts(text: str, lang_code: str, out_path: Path) -> None:
    tts = gTTS(text=text, lang=lang_code, slow=False)
    tts.save(str(out_path))


def _measure_duration(audio_path: Path) -> float:
    audio = AudioSegment.from_file(str(audio_path))
    return len(audio) / 1000.0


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

    Uses Edge-TTS neural voices by default for natural intonation,
    falling back to gTTS automatically if Edge-TTS fails.
    """
    tts_dir.mkdir(parents=True, exist_ok=True)
    voice = voice_override or lang_config.default_voice
    synthesized: List[SynthesizedSegment] = []
    total = len(segments)

    for i, seg in enumerate(segments, start=1):
        if not seg.translated_text:
            continue

        out_path = tts_dir / f"seg_{seg.index:04d}.mp3"

        if prefer_gtts:
            _synthesize_gtts(seg.translated_text, lang_config.gtts_lang, out_path)
        else:
            try:
                asyncio.run(_synthesize_edge_tts(seg.translated_text, voice, out_path))
            except Exception:
                _synthesize_gtts(seg.translated_text, lang_config.gtts_lang, out_path)

        duration = _measure_duration(out_path)
        synthesized.append(
            SynthesizedSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                audio_path=out_path,
                duration=duration,
                text=seg.translated_text,
            )
        )

        if progress_cb and (i % 5 == 0 or i == total):
            progress_cb(f"Synthesized speech for {i}/{total} segments")

    return synthesized
