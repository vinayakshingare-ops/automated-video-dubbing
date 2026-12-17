"""7-stage parallel orchestration pipeline with multi-speaker detection & timing."""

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
from .speaker_detection import detect_speakers, parse_speaker_voice_overrides
from .synthesizer import synthesize_segments
from .transcriber import extract_audio_wav, transcribe_audio
from .translator import TranslatedSegment, translate_segments
from .validation import validate_pipeline_segments


@dataclass
class DubbingOptions:
    url: str = ""
    video_file: Optional[Path] = None
    target_lang: str = "en"
    source_lang: str = "hi"
    output_dir: Path = Path("output")
    whisper_model: str = "small"
    device: str = "auto"
    compute_type: str = "auto"
    tts_engine: str = "edge"
    voice: Optional[str] = None
    tts_rate: str = "+2%"
    tts_pitch: str = "+1Hz"
    multi_speaker: bool = True
    speaker_voices: Optional[str] = None
    preserve_bg_music: bool = False
    prefer_gtts: bool = False
    use_whisper_translate: bool = False
    workers: int = 4
    whisper_batch_size: int = 16
    batch_size: int = 16
    chunk_duration: int = 300
    cookies_file: Optional[Path] = None
    cookies_from_browser: Optional[str] = None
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
    Execute the 7-stage dubbing workflow with speaker detection, pronunciation
    correction, intelligent timestamp sync, and FFprobe validation.
    """
    def emit(step: str, percent: int, message: str) -> None:
        if options.json_events:
            payload = json.dumps({"step": step, "percent": percent, "message": message})
            print(f"PROGRESS::{payload}", flush=True)
        print(f"[{percent:3d}%] [{step}] {message}", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="dubbing_job_"))
    pipeline_t0 = time.perf_counter()

    try:
        stage_timings = {}

        # [1/7] Downloading video (or loading local video file)
        t0 = time.perf_counter()
        if options.video_file is not None:
            src_file = options.video_file.resolve()
            if not src_file.exists():
                raise FileNotFoundError(f"Local video file not found: {src_file}")
            emit("download", 10, f"[1/7] Loading local video: {src_file.name}")
            import subprocess
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(src_file)],
                capture_output=True, text=True, check=True,
            )
            video_path = src_file
            title = src_file.stem
            duration = float(probe.stdout.strip() or 0.0)
            stage_timings["download"] = round(time.perf_counter() - t0, 2)
            emit("download", 25, f"[1/7] Loaded '{title}' ({duration:.1f}s) in {stage_timings['download']:.1f}s")
        else:
            emit("download", 5, f"[1/7] Downloading video: {options.url}")
            meta = download_youtube_video(
                url=options.url,
                work_dir=work_dir,
                cookies_file=options.cookies_file,
                cookies_from_browser=options.cookies_from_browser,
                progress_cb=lambda msg: emit("download", 15, msg),
            )
            video_path = Path(meta["video_path"])
            title = meta["title"]
            duration = meta["duration"]
            stage_timings["download"] = round(time.perf_counter() - t0, 2)
            emit("download", 25, f"[1/7] Downloaded '{title}' ({duration:.1f}s) in {stage_timings['download']:.1f}s")

        # [2/7] Extracting audio & resolving target language
        emit("transcribe", 28, "[2/7] Extracting 16kHz mono WAV & resolving target language...")
        wav_path = extract_audio_wav(video_path, work_dir / "source_audio.wav")

        target_lang_input = options.target_lang
        if on_target_lang_prompt is not None:
            target_lang_input = on_target_lang_prompt()
        lang_config: LanguageConfig = resolve_language(target_lang_input)

        # [3/7] Transcribing speech (in 5-min disk-checkpointed chunks) + Speaker Detection
        t0 = time.perf_counter()
        whisper_task = "translate" if (lang_config.code == "en" and options.use_whisper_translate) else "transcribe"
        ckpt_dir = options.output_dir.resolve() / ".checkpoints" / _sanitize_filename(title)
        emit("transcribe", 34, f"[3/7] Transcribing in {options.chunk_duration}s chunks (model={options.whisper_model}, task={whisper_task})...")
        detected_lang, segments = transcribe_audio(
            wav_path,
            model_name=options.whisper_model,
            source_language=options.source_lang,
            task=whisper_task,
            batch_size=options.whisper_batch_size,
            device=options.device,
            compute_type=options.compute_type,
            chunk_duration_sec=options.chunk_duration,
            checkpoint_dir=ckpt_dir,
            progress_cb=lambda msg: emit("transcribe", 42, msg),
        )

        if not segments:
            raise RuntimeError("No speech segments were detected in the video.")

        voice_overrides = parse_speaker_voice_overrides(options.speaker_voices)
        speaker_ids, speaker_profiles = detect_speakers(
            wav_path=wav_path,
            segments=segments,
            default_voice=options.voice or lang_config.default_voice,
            voice_overrides=voice_overrides,
            enabled=options.multi_speaker,
        )
        spk_summary = ", ".join(
            f"{p.speaker_id}({p.gender}/{p.median_f0_hz:.0f}Hz->{p.voice})"
            for p in speaker_profiles.values()
        )
        stage_timings["transcribe"] = round(time.perf_counter() - t0, 2)
        emit(
            "transcribe",
            50,
            f"[3/7] Transcribed {len(segments)} segments (lang='{detected_lang}') | Speakers: {spk_summary} in {stage_timings['transcribe']:.1f}s",
        )

        # [4/7] Translating into target language
        t0 = time.perf_counter()
        if whisper_task == "translate":
            stage_timings["translate"] = 0.0
            emit("translate", 65, f"[4/7] Used faster-whisper direct translation into English ({len(segments)} segments).")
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
            emit("translate", 55, f"[4/7] Translating {len(segments)} segments into {lang_config.name} ({lang_config.code})...")
            translated_segments = translate_segments(
                segments=segments,
                source_lang=detected_lang,
                target_lang=lang_config.code,
                max_workers=options.workers,
                batch_size=options.batch_size,
                progress_cb=lambda msg: emit("translate", 62, msg),
            )
            stage_timings["translate"] = round(time.perf_counter() - t0, 2)
            emit("translate", 65, f"[4/7] Translation complete in {stage_timings['translate']:.1f}s")

        # [5/7] Generating speaker-matched English voice with pronunciation correction
        t0 = time.perf_counter()
        engine_name = "gtts" if options.prefer_gtts else options.tts_engine
        emit(
            "synthesize",
            70,
            f"[5/7] Generating {lang_config.name} speech (tts={engine_name}, multi_speaker={options.multi_speaker})...",
        )
        synthesized = synthesize_segments(
            segments=translated_segments,
            lang_config=lang_config,
            tts_dir=work_dir / "tts",
            engine_name=engine_name,
            voice_override=options.voice,
            speaker_ids=speaker_ids,
            speaker_profiles=speaker_profiles,
            tts_rate=options.tts_rate,
            tts_pitch=options.tts_pitch,
            prefer_gtts=options.prefer_gtts,
            concurrency=max(8, options.workers * 2),
            progress_cb=lambda msg: emit("synthesize", 80, msg),
        )
        fallback_count = sum(1 for s in synthesized if s.engine_used.startswith("fallback:"))
        stage_timings["synthesize"] = round(time.perf_counter() - t0, 2)
        emit(
            "synthesize",
            85,
            f"[5/7] Generated {len(synthesized)}/{len(translated_segments)} clips (fallbacks={fallback_count}) in {stage_timings['synthesize']:.1f}s",
        )

        # [6/7] Synchronizing audio timeline
        t0 = time.perf_counter()
        emit("mix", 88, "[6/7] Synchronizing audio segments & checking for silent gaps...")
        aligned_audio_path = work_dir / "dubbed_track.mp3"
        _, resolved_timeline = build_aligned_audio_track(
            segments=synthesized,
            total_duration_sec=duration,
            work_dir=work_dir,
            output_audio_path=aligned_audio_path,
            max_workers=max(4, options.workers),
            return_timeline=True,
        )
        validation_report = validate_pipeline_segments(
            transcribed=segments,
            translated=translated_segments,
            synthesized=synthesized,
            timeline=resolved_timeline,
            target_lang=lang_config.code,
        )
        stage_timings["sync"] = round(time.perf_counter() - t0, 2)
        emit(
            "mix",
            92,
            f"[6/7] Audio synchronized in {stage_timings['sync']:.1f}s "
            f"(valid={validation_report['valid_segments']}/{validation_report['total_segments']}, "
            f"timing_review={validation_report['flagged_for_timing_review']})",
        )

        # [7/7] Exporting & validating final video
        t0 = time.perf_counter()
        safe_title = _sanitize_filename(title)
        output_filename = f"{safe_title}_dubbed_{lang_config.code}.mp4"
        output_path = options.output_dir.resolve() / output_filename

        emit("mix", 95, f"[7/7] Exporting final video -> {output_path}")
        merge_audio_with_video(
            video_path=video_path,
            dubbed_audio_path=aligned_audio_path,
            output_video_path=output_path,
            preserve_bg_music=options.preserve_bg_music,
            progress_cb=lambda msg: emit("mix", 98, msg),
        )
        stage_timings["export"] = round(time.perf_counter() - t0, 2)

        report_path = output_path.with_name(f"{output_path.stem}_validation_report.json")
        length_ratio_flags = []
        for t in translated_segments:
            if t.original_text and t.translated_text:
                ratio = len(t.translated_text) / max(1, len(t.original_text))
                if ratio < 0.3 or ratio > 3.0:
                    length_ratio_flags.append({
                        "index": t.index,
                        "ratio": round(ratio, 2),
                        "original": t.original_text[:60],
                        "translated": t.translated_text[:60],
                    })
        validation_report["length_ratio_flags"] = length_ratio_flags
        validation_report["stage_timings_sec"] = stage_timings
        report_path.write_text(json.dumps(validation_report, ensure_ascii=False, indent=2), encoding="utf-8")

        transcript_path = output_path.with_name(f"{output_path.stem}_transcript.json")
        transcript_path.write_text(
            json.dumps(
                [
                    {
                        "index": t.index,
                        "start": round(t.start, 3),
                        "end": round(t.end, 3),
                        "speaker": speaker_ids[i] if i < len(speaker_ids) else "speaker_0",
                        "original_text": t.original_text,
                        "translated_text": t.translated_text,
                    }
                    for i, t in enumerate(translated_segments)
                ],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Clean chunk checkpoints after verified export unless keep_temp is set
        if not options.keep_temp and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)

        total_elapsed = time.perf_counter() - pipeline_t0
        emit(
            "done",
            100,
            f"[7/7] Exported & validated in {stage_timings['export']:.1f}s (Total: {total_elapsed:.1f}s): {output_path}",
        )
        return output_path
    finally:
        if not options.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
