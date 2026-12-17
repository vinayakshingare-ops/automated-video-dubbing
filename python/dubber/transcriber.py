"""High-speed batched speech transcription powered by faster-whisper BatchedInferencePipeline."""

from dataclasses import dataclass
import os
from pathlib import Path
import site
import subprocess
import sys
from typing import Callable, List, Optional, Tuple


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
from faster_whisper import BatchedInferencePipeline, WhisperModel


@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str


def extract_audio_wav(video_path: Path, output_wav: Path) -> Path:
    """Extract 16kHz mono WAV audio from video for faster-whisper."""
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


def _coalesce_segments(
    raw_segments: List[TranscriptSegment],
    max_gap_sec: float = 0.6,
    max_duration_sec: float = 12.0,
    max_chars: int = 180,
) -> List[TranscriptSegment]:
    """
    Merge tiny adjacent Whisper fragments into natural sentence-sized segments.
    This reduces TTS/translation calls by ~2.5-3x and produces more natural speech.
    """
    if not raw_segments:
        return []

    merged: List[TranscriptSegment] = []
    cur = TranscriptSegment(
        index=0,
        start=raw_segments[0].start,
        end=raw_segments[0].end,
        text=raw_segments[0].text,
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
            cur.end = nxt.end
            cur.text = f"{cur.text} {nxt.text}".strip()
        else:
            merged.append(cur)
            cur = TranscriptSegment(
                index=len(merged),
                start=nxt.start,
                end=nxt.end,
                text=nxt.text,
            )

    merged.append(cur)
    for idx, seg in enumerate(merged):
        seg.index = idx
    return merged


def _resolve_device_and_compute(
    device: str = "auto",
    compute_type: str = "auto",
    model_name: str = "base",
    batch_size: int = 16,
) -> Tuple[str, str, int]:
    """
    Resolve optimal device, compute_type, and safe batch_size.
    Uses NVIDIA CUDA (int8_float16) when available for maximum speed on 4GB+ GPUs.
    """
    has_cuda = False
    try:
        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_cuda = False

    resolved_device = "cuda" if (device == "auto" and has_cuda) else ("cpu" if device == "auto" else device)

    if compute_type == "auto":
        resolved_compute = "int8_float16" if resolved_device == "cuda" else "int8"
    else:
        resolved_compute = compute_type

    # Keep batch size VRAM-safe for 4GB GPUs (e.g., GTX 1650) on larger models
    safe_batch = batch_size
    if resolved_device == "cuda" and model_name in ("medium", "large-v3"):
        safe_batch = min(batch_size, 8)

    return resolved_device, resolved_compute, safe_batch


def transcribe_audio(
    audio_path: Path,
    model_name: str = "base",
    task: str = "transcribe",
    batch_size: int = 16,
    device: str = "auto",
    compute_type: str = "auto",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[str, List[TranscriptSegment]]:
    """
    Transcribe audio using faster-whisper's BatchedInferencePipeline.
    Automatically uses NVIDIA CUDA GPU when available, with CPU int8 fallback.
    """
    cpu_threads = max(1, (os.cpu_count() or 4))
    resolved_device, resolved_compute, safe_batch = _resolve_device_and_compute(
        device=device,
        compute_type=compute_type,
        model_name=model_name,
        batch_size=batch_size,
    )

    if progress_cb:
        progress_cb(
            f"Loading faster-whisper ({model_name} on {resolved_device.upper()} / {resolved_compute})..."
        )

    try:
        model = WhisperModel(
            model_name,
            device=resolved_device,
            compute_type=resolved_compute,
            cpu_threads=cpu_threads,
        )
        batched_model = BatchedInferencePipeline(model=model)
        if progress_cb:
            progress_cb(f"Running GPU/CPU batched VAD transcription (batch_size={safe_batch})...")
        segments_iter, info = batched_model.transcribe(
            str(audio_path),
            task=task,
            batch_size=safe_batch,
            beam_size=1,
            vad_filter=True,
        )
        raw_segments_data = list(segments_iter)
    except Exception as exc:
        if resolved_device == "cuda":
            if progress_cb:
                progress_cb(f"CUDA fallback to CPU int8 ({exc})")
            model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
            batched_model = BatchedInferencePipeline(model=model)
            segments_iter, info = batched_model.transcribe(
                str(audio_path),
                task=task,
                batch_size=batch_size,
                beam_size=1,
                vad_filter=True,
            )
            raw_segments_data = list(segments_iter)
        else:
            raise

    raw_segments: List[TranscriptSegment] = []
    for idx, seg in enumerate(raw_segments_data):
        text = (seg.text or "").strip()
        if not text:
            continue
        raw_segments.append(
            TranscriptSegment(
                index=idx,
                start=float(seg.start),
                end=float(seg.end),
                text=text,
            )
        )

    coalesced = _coalesce_segments(raw_segments)
    if progress_cb:
        progress_cb(
            f"Coalesced {len(raw_segments)} raw fragments into {len(coalesced)} natural segments"
        )

    return (info.language or "unknown"), coalesced
