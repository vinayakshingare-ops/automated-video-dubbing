"""Chunked, VAD-filtered speech transcription powered by faster-whisper."""

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import gc
import json
import math
import os
from pathlib import Path
import re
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
from faster_whisper import WhisperModel


@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0


def extract_audio_wav(video_path: Path, output_wav: Path) -> Path:
    """Extract 16kHz mono WAV audio with EBU R128 loudness normalization for Whisper."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    if not probe.stdout.strip():
        raise RuntimeError(
            f"Input video '{video_path.name}' contains no audio stream (video-only DASH file). "
            "Please provide a video that includes an audio track."
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback without loudnorm on unusual audio codecs
        subprocess.run(
            [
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
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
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


def _resolve_device_and_compute(
    device: str = "auto",
    compute_type: str = "auto",
    model_name: str = "base",
    batch_size: int = 16,
) -> Tuple[str, str, int]:
    """Resolve optimal device, compute_type, and VRAM-safe batch_size."""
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

    safe_batch = batch_size
    if resolved_device == "cuda" and model_name in ("medium", "large-v3"):
        safe_batch = min(batch_size, 8)

    return resolved_device, resolved_compute, safe_batch


def _remove_phrase_loops(text: str) -> str:
    """Collapse consecutive repeated multi-word phrases inside one segment."""
    words = text.split()
    if len(words) < 6:
        return text
    for n in range(min(6, len(words) // 2), 1, -1):
        i = 0
        out: List[str] = []
        while i < len(words):
            phrase = words[i : i + n]
            out.extend(phrase)
            i += n
            while i + n <= len(words) and [w.lower() for w in words[i : i + n]] == [w.lower() for w in phrase]:
                i += n
        words = out
    return " ".join(words)


def validate_and_clean_segments(raw_segments: List[TranscriptSegment]) -> List[TranscriptSegment]:
    """
    Remove empty, invalid-timestamp, overlapping-duplicate, or hallucinated
    segments while preserving legitimate speech and monotonic timestamps.
    """
    cleaned: List[TranscriptSegment] = []
    prev_norm = ""
    prev_end = 0.0

    for seg in sorted(raw_segments, key=lambda s: (s.start, s.end)):
        text = _remove_phrase_loops((seg.text or "").strip())
        if not text:
            continue
        if seg.end <= seg.start or seg.start < 0:
            continue
        if seg.compression_ratio > 2.6 and seg.avg_logprob < -1.2:
            continue

        norm = re.sub(r"\s+", " ", text.lower())
        if prev_norm:
            similarity = SequenceMatcher(None, norm, prev_norm).ratio()
            if (norm == prev_norm or similarity >= 0.88) and len(norm) > 4:
                continue
            if seg.start < prev_end and similarity >= 0.70:
                continue

        adj_start = max(float(seg.start), prev_end)
        adj_end = float(seg.end)
        if adj_end <= adj_start + 0.05:
            continue

        cleaned.append(
            TranscriptSegment(
                index=len(cleaned),
                start=adj_start,
                end=adj_end,
                text=text,
                avg_logprob=seg.avg_logprob,
                no_speech_prob=seg.no_speech_prob,
                compression_ratio=seg.compression_ratio,
            )
        )
        prev_norm = norm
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
        cur_too_short = (cur.end - cur.start) < 1.5

        if (
            (not ends_sentence or (cur_too_short and gap <= 0.65))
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
    model_name: str = "small",
    source_language: Optional[str] = "hi",
    task: str = "transcribe",
    batch_size: int = 16,
    device: str = "auto",
    compute_type: str = "auto",
    chunk_duration_sec: int = 300,
    checkpoint_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[str, List[TranscriptSegment]]:
    """
    Transcribe (or directly translate with task='translate') in 5-minute chunks
    with disk checkpointing so global timestamps never reset and interrupted runs resume.
    Automatically falls back from GPU to CPU int8 on CUDA errors/OOM.
    """
    cpu_threads = max(1, (os.cpu_count() or 4))
    resolved_device, resolved_compute, _ = _resolve_device_and_compute(
        device=device,
        compute_type=compute_type,
        model_name=model_name,
        batch_size=batch_size,
    )

    lang_arg = None if (not source_language or source_language.lower() == "auto") else source_language.lower()

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(
            f"Loading faster-whisper ({model_name} on {resolved_device.upper()} / {resolved_compute}, task={task})..."
        )

    def _load_model(dev: str, comp: str) -> WhisperModel:
        return WhisperModel(
            model_name,
            device=dev,
            compute_type=comp,
            cpu_threads=cpu_threads,
        )

    model: Optional[WhisperModel] = None
    try:
        model = _load_model(resolved_device, resolved_compute)
    except Exception as exc:
        if resolved_device == "cuda":
            if progress_cb:
                progress_cb(f"CUDA unavailable/OOM ({exc}); falling back to CPU int8")
            model = _load_model("cpu", "int8")
            resolved_device = "cpu"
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
        ckpt_file = checkpoint_dir / f"chunk_{c_idx - 1:03d}_{task}.json" if checkpoint_dir else None
        if ckpt_file and ckpt_file.exists():
            try:
                saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
                for item in saved:
                    raw_segments.append(TranscriptSegment(**item))
                if progress_cb:
                    progress_cb(f"Resumed chunk {c_idx}/{total_chunks} from disk checkpoint ({len(saved)} segments)")
                continue
            except Exception:
                pass

        if progress_cb:
            progress_cb(f"Processing chunk {c_idx}/{total_chunks} (offset={offset_sec:.0f}s, task={task}, beam_size=5)...")

        def _transcribe_one_chunk(active_model: WhisperModel) -> List[TranscriptSegment]:
            segments_iter, _ = active_model.transcribe(
                str(chunk_path),
                language=lang_arg,
                task=task,
                beam_size=5,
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
            chunk_segs: List[TranscriptSegment] = []
            for seg in segments_iter:
                text = (seg.text or "").strip()
                if not text:
                    continue
                chunk_segs.append(
                    TranscriptSegment(
                        index=len(raw_segments) + len(chunk_segs),
                        start=float(seg.start) + offset_sec,
                        end=float(seg.end) + offset_sec,
                        text=text,
                        avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                        no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                        compression_ratio=float(getattr(seg, "compression_ratio", 1.0) or 1.0),
                    )
                )
            return chunk_segs

        try:
            chunk_segs = _transcribe_one_chunk(model)
        except Exception as exc:
            if resolved_device == "cuda":
                if progress_cb:
                    progress_cb(f"GPU error on chunk {c_idx} ({exc}); switching to CPU int8 fallback")
                del model
                gc.collect()
                model = _load_model("cpu", "int8")
                resolved_device = "cpu"
                chunk_segs = _transcribe_one_chunk(model)
            else:
                raise

        raw_segments.extend(chunk_segs)
        if ckpt_file:
            ckpt_file.write_text(
                json.dumps([asdict(s) for s in chunk_segs], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    del model
    gc.collect()

    cleaned = validate_and_clean_segments(raw_segments)
    coalesced = _coalesce_segments(cleaned)

    if progress_cb:
        progress_cb(
            f"Transcribed {len(raw_segments)} raw -> {len(cleaned)} valid -> {len(coalesced)} sentence segments"
        )

    return lang_arg, coalesced
