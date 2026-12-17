"""Chunked & parallel speech transcription powered by faster-whisper (CTranslate2)."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
from typing import Callable, List, Optional, Tuple
from faster_whisper import WhisperModel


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


def _split_audio_chunks(
    wav_path: Path,
    chunks_dir: Path,
    chunk_duration_sec: int = 120,
) -> List[Tuple[int, float, Path]]:
    """Split WAV into fixed-duration chunks using ffmpeg for parallel transcription."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    total_sec = _probe_duration_sec(wav_path)
    if total_sec <= chunk_duration_sec * 1.25:
        return [(0, 0.0, wav_path)]

    num_chunks = math.ceil(total_sec / chunk_duration_sec)
    chunks: List[Tuple[int, float, Path]] = []

    def _make_chunk(idx: int) -> Tuple[int, float, Path]:
        offset = idx * chunk_duration_sec
        out_chunk = chunks_dir / f"chunk_{idx:03d}.wav"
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
            str(out_chunk),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return (idx, float(offset), out_chunk)

    with ThreadPoolExecutor(max_workers=min(4, num_chunks)) as pool:
        futures = [pool.submit(_make_chunk, i) for i in range(num_chunks)]
        for fut in as_completed(futures):
            chunks.append(fut.result())

    chunks.sort(key=lambda c: c[0])
    return chunks


def transcribe_audio(
    audio_path: Path,
    model_name: str = "base",
    task: str = "transcribe",
    chunk_duration_sec: int = 120,
    max_workers: int = 3,
    compute_type: str = "int8",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[str, List[TranscriptSegment]]:
    """
    Transcribe audio in parallel chunks using faster-whisper with VAD filtering.

    CTranslate2 releases the Python GIL during inference, allowing concurrent
    chunk transcription on a shared WhisperModel instance.
    """
    model = WhisperModel(model_name, device="auto", compute_type=compute_type)
    chunks = _split_audio_chunks(
        audio_path,
        chunks_dir=audio_path.parent / "audio_chunks",
        chunk_duration_sec=chunk_duration_sec,
    )

    total_chunks = len(chunks)
    if progress_cb:
        progress_cb(f"Transcribing {total_chunks} audio chunk(s) with faster-whisper ({model_name}/{compute_type})...")

    chunk_results: List[Tuple[int, str, List[TranscriptSegment]]] = []

    def _transcribe_chunk(chunk_idx: int, offset_sec: float, chunk_path: Path) -> Tuple[int, str, List[TranscriptSegment]]:
        segments_iter, info = model.transcribe(
            str(chunk_path),
            task=task,
            vad_filter=True,
            beam_size=5,
        )
        local_segs: List[TranscriptSegment] = []
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            local_segs.append(
                TranscriptSegment(
                    index=0,
                    start=float(seg.start) + offset_sec,
                    end=float(seg.end) + offset_sec,
                    text=text,
                )
            )
        return chunk_idx, (info.language or "unknown"), local_segs

    workers = min(max_workers, total_chunks)
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_transcribe_chunk, idx, offset, path)
            for idx, offset, path in chunks
        ]
        for fut in as_completed(futures):
            chunk_results.append(fut.result())
            completed += 1
            if progress_cb:
                progress_cb(f"Transcribed chunk {completed}/{total_chunks}")

    chunk_results.sort(key=lambda r: r[0])
    detected_lang = chunk_results[0][1] if chunk_results else "unknown"

    merged: List[TranscriptSegment] = []
    global_idx = 0
    for _, _, segs in chunk_results:
        for seg in segs:
            merged.append(
                TranscriptSegment(
                    index=global_idx,
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                )
            )
            global_idx += 1

    return detected_lang, merged
