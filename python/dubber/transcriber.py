"""Chunked, VAD-filtered speech transcription powered by faster-whisper."""

from dataclasses import dataclass
import gc
import math
import os
from pathlib import Path
import re
import site
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple


def _register_nvidia_dlls() -> None:
    """Add pip-installed NVIDIA CUDA/cuDNN bin folders to Windows DLL search path."""
    if sys.platform != "win32":
        return
    candidates = []
    for sp in site.getsitepackages():
        nvidia_root = Path(sp) / "nvidia"
        if nvidia_root.is_dir():
            candidates.extend(nvidia_root.glob("*/bin"))
    for bin_dir in candidates:
        if bin_dir.is_dir():
            bin_str = str(bin_dir)
            if bin_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(bin_str)
            except OSError:
                pass


_register_nvidia_dlls()

import ctranslate2
from faster_whisper import WhisperModel
from .duplicate_detector import (
    DuplicateTracker,
    clean_processing_phrase_loops,
    is_overlapping_duplicate,
)


@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0
    needs_review: bool = False


def extract_audio_wav(video_path: Path, output_wav: Path) -> Path:
    """Extract 16kHz mono WAV audio from video for Whisper."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_wav


def _probe_duration_sec(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip() or 0.0)


def probe_nvidia_gpu() -> Dict[str, object]:
    """Dynamically detect NVIDIA GPU name and VRAM (MB) without assuming hardware."""
    info: Dict[str, object] = {"cuda_available": False, "gpu_name": None, "vram_total_mb": 0, "vram_free_mb": 0}
    try:
        if ctranslate2.get_cuda_device_count() <= 0:
            return info
        info["cuda_available"] = True
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                info["gpu_name"] = parts[0]
                info["vram_total_mb"] = int(float(parts[1]))
                info["vram_free_mb"] = int(float(parts[2]))
    except Exception:
        pass
    return info


def select_whisper_model_for_vram(requested_model: str, gpu_info: Dict[str, object]) -> str:
    """Select an appropriate Whisper model based on actual detected VRAM when 'auto' is requested."""
    if requested_model != "auto":
        return requested_model
    if not gpu_info.get("cuda_available"):
        return "base"
    free_mb = int(gpu_info.get("vram_free_mb") or gpu_info.get("vram_total_mb") or 0)
    if free_mb >= 5500:
        return "large-v3"
    if free_mb >= 2800:
        return "medium"
    if free_mb >= 1600:
        return "small"
    return "base"


def _resolve_device_and_compute(
    device: str = "auto",
    compute_type: str = "auto",
    model_name: str = "base",
    batch_size: int = 16,
) -> Tuple[str, str, int]:
    """Resolve optimal device, compute_type, and VRAM-safe batch_size."""
    gpu_info = probe_nvidia_gpu()
    has_cuda = bool(gpu_info["cuda_available"])
    resolved_device = "cuda" if (device == "auto" and has_cuda) else ("cpu" if device == "auto" else device)

    if compute_type == "auto":
        if resolved_device == "cuda":
            total_mb = int(gpu_info.get("vram_total_mb") or 0)
            resolved_compute = "float16" if total_mb >= 7500 else "int8_float16"
        else:
            resolved_compute = "int8"
    else:
        resolved_compute = compute_type

    safe_batch = batch_size
    if resolved_device == "cuda" and model_name in ("medium", "large-v3"):
        safe_batch = min(batch_size, 8)

    return resolved_device, resolved_compute, safe_batch


def validate_and_clean_segments(
    raw_segments: List[TranscriptSegment],
    tracker: Optional[DuplicateTracker] = None,
) -> List[TranscriptSegment]:
    """
    Remove empty, invalid-timestamp, overlapping-duplicate, or hallucinated
    segments while retaining uncertain speech with `needs_review=True` and logging
    all corrected duplicates.
    """
    cleaned: List[TranscriptSegment] = []
    prev_norm = ""
    prev_end = 0.0

    for seg in sorted(raw_segments, key=lambda s: (s.start, s.end)):
        raw_text = (seg.text or "").strip()
        # Collapse repeated Devanagari diacritics/matras (e.g., लूँँँँ -> लूँ)
        raw_text = re.sub(r"([\u0900-\u0903\u093A-\u094F\u0951-\u0957])\1+", r"\1", raw_text)
        if not raw_text:
            continue
        if seg.end <= seg.start or seg.start < 0:
            continue
        if seg.compression_ratio > 2.6 and seg.avg_logprob < -1.2:
            if tracker:
                tracker.record("transcription", seg.index, "compression_hallucination", raw_text, "")
            continue

        text, loop_changed = clean_processing_phrase_loops(raw_text)
        if loop_changed and tracker:
            tracker.record("transcription", seg.index, "phrase_loop", raw_text, text)

        is_dup, sim = is_overlapping_duplicate(text, seg.start, seg.end, prev_norm, prev_end)
        if is_dup:
            if tracker:
                tracker.record("transcription", seg.index, f"overlapping_duplicate(sim={sim:.2f})", text, "")
            continue

        adj_start = max(float(seg.start), prev_end)
        adj_end = float(seg.end)
        if adj_end <= adj_start + 0.05:
            continue

        needs_review = seg.avg_logprob < -0.95 or seg.no_speech_prob > 0.55

        cleaned.append(
            TranscriptSegment(
                index=len(cleaned),
                start=adj_start,
                end=adj_end,
                text=text,
                avg_logprob=seg.avg_logprob,
                no_speech_prob=seg.no_speech_prob,
                compression_ratio=seg.compression_ratio,
                needs_review=needs_review,
            )
        )
        prev_norm = text
        prev_end = adj_end

    return cleaned


def _coalesce_segments(
    raw_segments: List[TranscriptSegment],
    max_gap_sec: float = 0.55,
    max_duration_sec: float = 11.0,
    max_chars: int = 160,
) -> List[TranscriptSegment]:
    """
    Merge short adjacent fragments into natural sentence-level segments while
    preserving accurate monotonic start/end timestamps.
    """
    if not raw_segments:
        return []

    merged: List[TranscriptSegment] = []
    cur = TranscriptSegment(
        index=0,
        start=raw_segments[0].start,
        end=raw_segments[0].end,
        text=raw_segments[0].text,
        avg_logprob=raw_segments[0].avg_logprob,
        no_speech_prob=raw_segments[0].no_speech_prob,
        compression_ratio=raw_segments[0].compression_ratio,
    )

    for nxt in raw_segments[1:]:
        gap = nxt.start - cur.end
        combined_dur = nxt.end - cur.start
        combined_len = len(cur.text) + 1 + len(nxt.text)
        ends_sentence = cur.text.endswith((".", "?", "!", "।", "。", "！", "？"))

        if (
            not ends_sentence
            and gap <= max_gap_sec
            and combined_dur <= max_duration_sec
            and combined_len <= max_chars
        ):
            cur.end = max(cur.end, nxt.end)
            cur.text = f"{cur.text} {nxt.text}".strip()
            cur.avg_logprob = min(cur.avg_logprob, nxt.avg_logprob)
        else:
            merged.append(cur)
            cur = TranscriptSegment(
                index=len(merged),
                start=nxt.start,
                end=nxt.end,
                text=nxt.text,
                avg_logprob=nxt.avg_logprob,
                no_speech_prob=nxt.no_speech_prob,
                compression_ratio=nxt.compression_ratio,
            )

    merged.append(cur)
    for idx, seg in enumerate(merged):
        seg.index = idx
    return merged


def _split_long_audio(
    wav_path: Path,
    chunks_dir: Path,
    chunk_duration_sec: int = 600,
) -> List[Tuple[float, Path]]:
    """Split audio >15 minutes into manageable 10-minute WAV chunks to cap RAM."""
    total_sec = _probe_duration_sec(wav_path)
    if total_sec <= chunk_duration_sec * 1.5:
        return [(0.0, wav_path)]

    chunks_dir.mkdir(parents=True, exist_ok=True)
    num_chunks = math.ceil(total_sec / chunk_duration_sec)
    chunks: List[Tuple[float, Path]] = []

    for idx in range(num_chunks):
        offset = float(idx * chunk_duration_sec)
        chunk_path = chunks_dir / f"chunk_{idx:03d}.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            str(offset),
            "-t",
            str(chunk_duration_sec),
            "-i",
            str(wav_path),
            "-acodec",
            "copy",
            str(chunk_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        chunks.append((offset, chunk_path))

    return chunks


def detect_audio_language(
    audio_path: Path,
    model: WhisperModel,
) -> str:
    """Detect the spoken language consistently once from the full audio track."""
    _, info = model.transcribe(
        str(audio_path),
        task="transcribe",
        beam_size=1,
        vad_filter=True,
    )
    return info.language or "hi"


def transcribe_audio(
    audio_path: Path,
    model_name: str = "medium",
    source_language: Optional[str] = "hi",
    task: str = "transcribe",
    batch_size: int = 16,
    device: str = "auto",
    compute_type: str = "auto",
    chunk_duration_sec: int = 600,
    duplicate_tracker: Optional[DuplicateTracker] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[str, List[TranscriptSegment]]:
    """
    Transcribe Hindi/multilingual speech into original-language text segments with
    word-level timestamp refinement, dynamic VRAM selection, VAD filtering,
    duplicate tracking, and long-video chunking.
    """
    cpu_threads = max(1, (os.cpu_count() or 4))
    gpu_info = probe_nvidia_gpu()
    chosen_model = select_whisper_model_for_vram(model_name, gpu_info)
    resolved_device, resolved_compute, _ = _resolve_device_and_compute(
        device=device,
        compute_type=compute_type,
        model_name=chosen_model,
        batch_size=batch_size,
    )

    lang_arg = None if (not source_language or source_language.lower() == "auto") else source_language.lower()

    if progress_cb:
        gpu_label = f"{gpu_info['gpu_name']} ({gpu_info['vram_free_mb']}MB free)" if gpu_info.get("gpu_name") else resolved_device.upper()
        progress_cb(
            f"Loading faster-whisper ({chosen_model} on {gpu_label} / {resolved_compute})..."
        )

    def _load_model(m_name: str, dev: str, comp: str) -> WhisperModel:
        return WhisperModel(
            m_name,
            device=dev,
            compute_type=comp,
            cpu_threads=cpu_threads,
        )

    try:
        model = _load_model(chosen_model, resolved_device, resolved_compute)
    except Exception as exc:
        if resolved_device == "cuda":
            if progress_cb:
                progress_cb(f"CUDA unavailable/OOM ({exc}); falling back to CPU int8")
            model = _load_model(chosen_model if chosen_model != "large-v3" else "medium", "cpu", "int8")
        else:
            raise

    chunks = _split_long_audio(
        audio_path,
        chunks_dir=audio_path.parent / "transcribe_chunks",
        chunk_duration_sec=chunk_duration_sec,
    )

    if lang_arg is None:
        _, info = model.transcribe(
            str(chunks[0][1]),
            task="transcribe",
            beam_size=1,
            vad_filter=True,
        )
        lang_arg = info.language or "hi"
        if progress_cb:
            progress_cb(f"Detected full-track language: '{lang_arg}' (prob={info.language_probability:.2f})")

    raw_segments: List[TranscriptSegment] = []
    total_chunks = len(chunks)

    for c_idx, (offset_sec, chunk_path) in enumerate(chunks, start=1):
        if progress_cb:
            progress_cb(f"Transcribing chunk {c_idx}/{total_chunks} (language='{lang_arg}', beam_size=5, word_timestamps=True)...")

        segments_iter, _ = model.transcribe(
            str(chunk_path),
            language=lang_arg,
            task="transcribe",
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 250,
            },
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
        )

        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            words = getattr(seg, "words", None)
            w_start = float(words[0].start) if words else float(seg.start)
            w_end = float(words[-1].end) if words else float(seg.end)
            raw_segments.append(
                TranscriptSegment(
                    index=len(raw_segments),
                    start=w_start + offset_sec,
                    end=max(w_end, w_start + 0.05) + offset_sec,
                    text=text,
                    avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                    compression_ratio=float(getattr(seg, "compression_ratio", 1.0) or 1.0),
                )
            )

    # Free Whisper GPU/CPU memory immediately after transcription
    del model
    gc.collect()

    cleaned = validate_and_clean_segments(raw_segments, tracker=duplicate_tracker)
    coalesced = _coalesce_segments(cleaned)

    flagged = sum(1 for s in coalesced if s.needs_review)
    if progress_cb:
        progress_cb(
            f"Transcribed {len(raw_segments)} raw -> {len(cleaned)} valid -> {len(coalesced)} segments (flagged_for_review={flagged})"
        )

    return lang_arg, coalesced
