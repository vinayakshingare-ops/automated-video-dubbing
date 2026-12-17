"""7-stage parallel orchestration pipeline with per-stage timing and validation."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Callable, Optional

from .config import LanguageConfig, resolve_language
from .downloader import download_youtube_video
from .mixer import build_aligned_audio_track, merge_audio_with_video
from .synthesizer import synthesize_segments
from .transcriber import extract_audio_wav, transcribe_audio
from .translator import translate_segments


@dataclass
class DubbingOptions:
    url: str
    target_lang: str = "en"
    source_lang: str = "hi"
    output_dir: Path = Path("output")
    whisper_model: str = "medium"
    device: str = "auto"
    compute_type: str = "auto"
    tts_engine: str = "edge"
    voice: Optional[str] = None
    prefer_gtts: bool = False
    use_whisper_translate: bool = False
    workers: int = 4
    whisper_batch_size: int = 16
    batch_size: int = 16
    chunk_duration: int = 600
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
    Execute the 7-stage dubbing workflow with per-stage timing and validation.
    """
    def emit(step: str, percent: int, message: str) -> None:
        if options.json_events:
            payload = json.dumps({"step": step, "percent": percent, "message": message})
            print(f"PROGRESS::{payload}", flush=True)
        print(f"[{percent:3d}%] [{step}] {message}", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="dubbing_job_"))
    pipeline_t0 = time.perf_counter()

    try:
        # [1/7] Downloading video
        t0 = time.perf_counter()
        emit("download", 5, f"[1/7] Downloading video: {options.url}")
        meta = download_youtube_video(
            url=options.url,
            work_dir=work_dir,
            progress_cb=lambda msg: emit("download", 15, msg),
        )
        video_path = Path(meta["video_path"])
        title = meta["title"]
        duration = meta["duration"]
        emit("download", 25, f"[1/7] Downloaded '{title}' ({duration:.1f}s) in {time.perf_counter() - t0:.1f}s")

        # [2/7] Extracting audio & resolving target language
        t0 = time.perf_counter()
        emit("transcribe", 30, "[2/7] Extracting 16kHz mono WAV & resolving language...")
        wav_path = extract_audio_wav(video_path, work_dir / "source_audio.wav")

        target_lang_input = options.target_lang
        if on_target_lang_prompt is not None:
            target_lang_input = on_target_lang_prompt()
        lang_config: LanguageConfig = resolve_language(target_lang_input)

        # [3/7] Transcribing source speech (always separate from translation)
        emit("transcribe", 36, f"[3/7] Transcribing speech (model={options.whisper_model}, source={options.source_lang})...")
        detected_lang, segments = transcribe_audio(
            wav_path,
            model_name=options.whisper_model,
            source_language=options.source_lang,
            task="transcribe",
            batch_size=options.whisper_batch_size,
            device=options.device,
            compute_type=options.compute_type,
            chunk_duration_sec=options.chunk_duration,
            progress_cb=lambda msg: emit("transcribe", 44, msg),
        )

        if not segments:
            raise RuntimeError("No speech segments were detected in the video.")

        emit(
            "transcribe",
            50,
            f"[3/7] Transcribed {len(segments)} segments (lang='{detected_lang}') in {time.perf_counter() - t0:.1f}s",
        )

        # [4/7] Translating into target language
        t0 = time.perf_counter()
        emit("translate", 55, f"[4/7] Translating {len(segments)} segments into {lang_config.name} ({lang_config.code})...")
        translated_segments = translate_segments(
            segments=segments,
            source_lang=detected_lang,
            target_lang=lang_config.code,
            max_workers=options.workers,
            batch_size=options.batch_size,
            progress_cb=lambda msg: emit("translate", 62, msg),
        )
        emit("translate", 65, f"[4/7] Translation complete in {time.perf_counter() - t0:.1f}s")

        # [5/7] Generating English voice
        t0 = time.perf_counter()
        engine_name = "gtts" if options.prefer_gtts else options.tts_engine
        consistent_voice = options.voice or lang_config.default_voice
        emit("synthesize", 70, f"[5/7] Generating {lang_config.name} voice ({engine_name}, voice={consistent_voice})...")
        synthesized = synthesize_segments(
            segments=translated_segments,
            lang_config=lang_config,
            tts_dir=work_dir / "tts",
            engine_name=engine_name,
            voice_override=consistent_voice,
            prefer_gtts=options.prefer_gtts,
            concurrency=max(8, options.workers * 2),
            progress_cb=lambda msg: emit("synthesize", 80, msg),
        )
        fallback_count = sum(1 for s in synthesized if s.engine_used.startswith("fallback:"))
        emit(
            "synthesize",
            85,
            f"[5/7] Generated {len(synthesized)}/{len(translated_segments)} clips (fallbacks={fallback_count}) in {time.perf_counter() - t0:.1f}s",
        )

        # [6/7] Synchronizing audio timeline
        t0 = time.perf_counter()
        emit("mix", 88, "[6/7] Synchronizing audio segments on full-length timeline...")
        aligned_audio_path = work_dir / "dubbed_track.mp3"
        build_aligned_audio_track(
            segments=synthesized,
            total_duration_sec=duration,
            work_dir=work_dir,
            output_audio_path=aligned_audio_path,
            max_workers=max(4, options.workers),
        )
        emit("mix", 92, f"[6/7] Audio synchronized in {time.perf_counter() - t0:.1f}s")

        # [7/7] Exporting & validating final video
        t0 = time.perf_counter()
        safe_title = _sanitize_filename(title)
        output_filename = f"{safe_title}_dubbed_{lang_config.code}.mp4"
        output_path = options.output_dir.resolve() / output_filename

        emit("mix", 95, f"[7/7] Exporting final video (stripping original audio) -> {output_path}")
        merge_audio_with_video(
            video_path=video_path,
            dubbed_audio_path=aligned_audio_path,
            output_video_path=output_path,
            progress_cb=lambda msg: emit("mix", 98, msg),
        )

        total_elapsed = time.perf_counter() - pipeline_t0
        emit(
            "done",
            100,
            f"[7/7] Exported & validated in {time.perf_counter() - t0:.1f}s (Total: {total_elapsed:.1f}s): {output_path}",
        )
        return output_path
    finally:
        if not options.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
