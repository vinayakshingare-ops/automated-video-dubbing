"""End-to-end orchestration pipeline for automated video dubbing."""

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import LanguageConfig, resolve_language
from .downloader import download_youtube_video
from .mixer import build_aligned_audio_track, merge_audio_with_video
from .synthesizer import synthesize_segments
from .transcriber import extract_audio_wav, transcribe_audio
from .translator import TranslatedSegment, translate_segments


@dataclass
class DubbingOptions:
    url: str
    target_lang: str = "en"
    output_dir: Path = Path("output")
    whisper_model: str = "base"
    voice: Optional[str] = None
    prefer_gtts: bool = False
    use_whisper_translate: bool = False
    keep_temp: bool = False
    json_events: bool = False


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/*?:"<>|]+', "", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:80] or "dubbed_video"


def run_dubbing_pipeline(
    options: DubbingOptions,
    on_target_lang_prompt: Optional[Callable[[], str]] = None,
) -> Path:
    """
    Execute the complete dubbing workflow and return the path to the final MP4.

    If `on_target_lang_prompt` is provided, it is called right before translation
    so the user can interactively choose the target language in the terminal.
    """
    def emit(step: str, percent: int, message: str) -> None:
        if options.json_events:
            payload = json.dumps({"step": step, "percent": percent, "message": message})
            print(f"PROGRESS::{payload}", flush=True)
        print(f"[{percent:3d}%] [{step}] {message}", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="dubbing_job_"))
    try:
        emit("download", 5, f"Downloading YouTube video: {options.url}")
        meta = download_youtube_video(
            url=options.url,
            work_dir=work_dir,
            progress_cb=lambda msg: emit("download", 15, msg),
        )
        video_path = Path(meta["video_path"])
        title = meta["title"]
        duration = meta["duration"]
        emit("download", 25, f"Downloaded '{title}' ({duration:.1f}s)")

        emit("transcribe", 30, "Extracting audio for Whisper transcription...")
        wav_path = extract_audio_wav(video_path, work_dir / "source_audio.wav")

        # Prompt for target language before translation if callback is supplied
        target_lang_input = options.target_lang
        if on_target_lang_prompt is not None:
            target_lang_input = on_target_lang_prompt()

        lang_config: LanguageConfig = resolve_language(target_lang_input)
        emit("transcribe", 38, f"Transcribing speech with Whisper ({options.whisper_model})...")

        whisper_task = "translate" if (lang_config.code == "en" and options.use_whisper_translate) else "transcribe"
        detected_lang, segments = transcribe_audio(
            wav_path,
            model_name=options.whisper_model,
            task=whisper_task,
        )

        if not segments:
            raise RuntimeError("No speech segments were detected in the video.")

        emit(
            "transcribe",
            50,
            f"Detected language: '{detected_lang}' | Extracted {len(segments)} speech segments",
        )

        if whisper_task == "translate":
            emit("translate", 60, "Used Whisper direct translation into English.")
            translated_segments = [
                TranslatedSegment(
                    index=s.index,
                    start=s.start,
                    end=s.end,
                    original_text=s.text,
                    translated_text=s.text,
                )
                for s in segments
            ]
        else:
            emit("translate", 55, f"Translating {len(segments)} segments into {lang_config.name} ({lang_config.code})...")
            translated_segments = translate_segments(
                segments=segments,
                source_lang=detected_lang,
                target_lang=lang_config.code,
                progress_cb=lambda msg: emit("translate", 62, msg),
            )
            emit("translate", 65, f"Translation into {lang_config.name} complete.")

        emit("synthesize", 70, f"Synthesizing natural {lang_config.name} speech...")
        synthesized = synthesize_segments(
            segments=translated_segments,
            lang_config=lang_config,
            tts_dir=work_dir / "tts",
            voice_override=options.voice,
            prefer_gtts=options.prefer_gtts,
            progress_cb=lambda msg: emit("synthesize", 80, msg),
        )
        emit("synthesize", 85, f"Synthesized {len(synthesized)} audio clips.")

        emit("mix", 88, "Aligning dubbed clips to original timestamps (atempo)...")
        aligned_audio_path = work_dir / "dubbed_track.mp3"
        build_aligned_audio_track(
            segments=synthesized,
            total_duration_sec=duration,
            work_dir=work_dir,
            output_audio_path=aligned_audio_path,
        )

        safe_title = _sanitize_filename(title)
        output_filename = f"{safe_title}_dubbed_{lang_config.code}.mp4"
        output_path = options.output_dir.resolve() / output_filename

        emit("mix", 94, f"Merging dubbed audio with video -> {output_path}")
        merge_audio_with_video(
            video_path=video_path,
            dubbed_audio_path=aligned_audio_path,
            output_video_path=output_path,
        )

        emit("done", 100, f"Dubbed video saved successfully: {output_path}")
        return output_path
    finally:
        if not options.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
