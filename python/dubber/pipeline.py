"""7-stage parallel orchestration pipeline with multi-speaker detection & timing."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Callable, Optional

from .audio_quality_checker import check_synthesized_coverage, detect_unexpected_gaps
from .config import LanguageConfig, resolve_language
from .downloader import download_youtube_video
from .duplicate_detector import DuplicateTracker
from .mixer import build_aligned_audio_track, merge_audio_with_video
from .speaker_detection import detect_speakers, parse_speaker_voice_overrides
from .speech_validation import detect_speech_intervals_silero, validate_transcription_against_vad
from .synthesizer import synthesize_segments
from .transcriber import extract_audio_wav, transcribe_audio
from .translation_validator import validate_translations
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
    multi_speaker: bool = True
    speaker_voices: Optional[str] = None
    preserve_bg_music: bool = False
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
    duplicate_tracker = DuplicateTracker()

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
        emit("transcribe", 28, "[2/7] Extracting 16kHz mono WAV & resolving target language...")
        wav_path = extract_audio_wav(video_path, work_dir / "source_audio.wav")

        target_lang_input = options.target_lang
        if on_target_lang_prompt is not None:
            target_lang_input = on_target_lang_prompt()
        lang_config: LanguageConfig = resolve_language(target_lang_input)

        # [3/7] Transcribing speech + Silero VAD validation + Speaker Detection
        t0 = time.perf_counter()
        emit("transcribe", 34, f"[3/7] Transcribing speech (model={options.whisper_model}, source={options.source_lang})...")
        vad_intervals = detect_speech_intervals_silero(wav_path)
        detected_lang, segments = transcribe_audio(
            wav_path,
            model_name=options.whisper_model,
            source_language=options.source_lang,
            task="transcribe",
            batch_size=options.whisper_batch_size,
            device=options.device,
            compute_type=options.compute_type,
            chunk_duration_sec=options.chunk_duration,
            duplicate_tracker=duplicate_tracker,
            progress_cb=lambda msg: emit("transcribe", 42, msg),
        )
        vad_report = validate_transcription_against_vad(vad_intervals, segments)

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
        emit(
            "transcribe",
            50,
            f"[3/7] Transcribed {len(segments)} segments (lang='{detected_lang}') | Speakers: {spk_summary} in {time.perf_counter() - t0:.1f}s",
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
        translation_report = validate_translations(translated_segments, target_lang=lang_config.code)
        emit("translate", 65, f"[4/7] Translation complete in {time.perf_counter() - t0:.1f}s (untranslated={translation_report['untranslated_hindi_count']})")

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
            prefer_gtts=options.prefer_gtts,
            concurrency=max(8, options.workers * 2),
            progress_cb=lambda msg: emit("synthesize", 80, msg),
        )
        fallback_count = sum(1 for s in synthesized if s.engine_used.startswith("fallback:"))
        coverage_report = check_synthesized_coverage(translated_segments, synthesized)
        gap_report = detect_unexpected_gaps(synthesized, duration)
        emit(
            "synthesize",
            85,
            f"[5/7] Generated {len(synthesized)}/{len(translated_segments)} clips (fallbacks={fallback_count}, missing={len(coverage_report['missing_indices'])}) in {time.perf_counter() - t0:.1f}s",
        )

        # [6/7] Synchronizing audio timeline
        t0 = time.perf_counter()
        emit("mix", 88, "[6/7] Synchronizing audio segments & checking for silent gaps...")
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

        emit("mix", 95, f"[7/7] Exporting final video -> {output_path}")
        merge_audio_with_video(
            video_path=video_path,
            dubbed_audio_path=aligned_audio_path,
            output_video_path=output_path,
            preserve_bg_music=options.preserve_bg_music,
            progress_cb=lambda msg: emit("mix", 98, msg),
        )

        # Save full structured processing & validation report alongside the MP4
        report_path = output_path.with_name(f"{output_path.stem}_report.json")
        report_data = {
            "source_url": options.url,
            "output_video": str(output_path),
            "detected_source_language": detected_lang,
            "target_language": lang_config.code,
            "duration_sec": duration,
            "silero_vad_report": vad_report,
            "duplicate_detection_report": duplicate_tracker.to_report(),
            "translation_validation_report": translation_report,
            "audio_coverage_report": coverage_report,
            "unexpected_silent_gaps": gap_report,
            "segments": [
                {
                    "index": t.index,
                    "start": round(t.start, 3),
                    "end": round(t.end, 3),
                    "speaker": speaker_ids[i] if i < len(speaker_ids) else "speaker_0",
                    "hindi_text": t.original_text,
                    "english_text": t.translated_text,
                    "needs_review": segments[i].needs_review if i < len(segments) else False,
                }
                for i, t in enumerate(translated_segments)
            ],
        }
        report_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")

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
