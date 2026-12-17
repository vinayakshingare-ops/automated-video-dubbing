"""High-efficiency parallel orchestration pipeline for automated video dubbing."""

from dataclasses import dataclass
import json
import re
import shutil
import tempfile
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
    source_lang: str = "hi"
    output_dir: Path = Path("output")
    whisper_model: str = "base"
    device: str = "auto"
    compute_type: str = "auto"
    tts_engine: str = "edge"
    voice: Optional[str] = None
    prefer_gtts: bool = False
    use_whisper_translate: bool = False
    workers: int = 4
    whisper_batch_size: int = 16
    batch_size: int = 16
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
    Execute the parallelized dubbing workflow and return the path to the final MP4.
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

        emit("transcribe", 30, "Extracting 16kHz mono audio for faster-whisper...")
        wav_path = extract_audio_wav(video_path, work_dir / "source_audio.wav")

        target_lang_input = options.target_lang
        if on_target_lang_prompt is not None:
            target_lang_input = on_target_lang_prompt()

        lang_config: LanguageConfig = resolve_language(target_lang_input)
        whisper_task = "translate" if (lang_config.code == "en" and options.use_whisper_translate) else "transcribe"

        detected_lang, segments = transcribe_audio(
            wav_path,
            model_name=options.whisper_model,
            source_language=options.source_lang,
            task=whisper_task,
            batch_size=options.whisper_batch_size,
            device=options.device,
            compute_type=options.compute_type,
            progress_cb=lambda msg: emit("transcribe", 42, msg),
        )

        if not segments:
            raise RuntimeError("No speech segments were detected in the video.")

        emit(
            "transcribe",
            50,
            f"Detected '{detected_lang}' | Extracted {len(segments)} segments via faster-whisper",
        )

        if whisper_task == "translate":
            emit("translate", 65, "Used faster-whisper direct translation into English.")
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
            emit(
                "translate",
                55,
                f"Batch-translating {len(segments)} segments into {lang_config.name} ({lang_config.code})...",
            )
            translated_segments = translate_segments(
                segments=segments,
                source_lang=detected_lang,
                target_lang=lang_config.code,
                max_workers=options.workers,
                batch_size=options.batch_size,
                progress_cb=lambda msg: emit("translate", 62, msg),
            )
            emit("translate", 65, f"Translation into {lang_config.name} complete.")

        engine_name = "gtts" if options.prefer_gtts else options.tts_engine
        emit("synthesize", 70, f"Synthesizing {lang_config.name} speech in parallel ({engine_name})...")
        synthesized = synthesize_segments(
            segments=translated_segments,
            lang_config=lang_config,
            tts_dir=work_dir / "tts",
            engine_name=engine_name,
            voice_override=options.voice,
            prefer_gtts=options.prefer_gtts,
            concurrency=max(8, options.workers * 2),
            progress_cb=lambda msg: emit("synthesize", 80, msg),
        )
        fallback_count = sum(1 for s in synthesized if s.engine_used.startswith("fallback:"))
        emit(
            "synthesize",
            85,
            f"Synthesized {len(synthesized)}/{len(translated_segments)} audio clips (fallbacks: {fallback_count}).",
        )

        emit("mix", 88, "Time-aligning dubbed clips in parallel (ffmpeg atempo)...")
        aligned_audio_path = work_dir / "dubbed_track.mp3"
        build_aligned_audio_track(
            segments=synthesized,
            total_duration_sec=duration,
            work_dir=work_dir,
            output_audio_path=aligned_audio_path,
            max_workers=max(4, options.workers),
        )

        safe_title = _sanitize_filename(title)
        output_filename = f"{safe_title}_dubbed_{lang_config.code}.mp4"
        output_path = options.output_dir.resolve() / output_filename

        emit("mix", 94, f"Stripping original audio and muxing dubbed track -> {output_path}")
        merge_audio_with_video(
            video_path=video_path,
            dubbed_audio_path=aligned_audio_path,
            output_video_path=output_path,
            progress_cb=lambda msg: emit("mix", 97, msg),
        )

        emit("done", 100, f"Dubbed video saved successfully: {output_path}")
        return output_path
    finally:
        if not options.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
