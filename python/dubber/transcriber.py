"""High-speed batched speech transcription powered by faster-whisper BatchedInferencePipeline."""

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import Callable, List, Optional, Tuple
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


def transcribe_audio(
    audio_path: Path,
    model_name: str = "base",
    task: str = "transcribe",
    batch_size: int = 16,
    compute_type: str = "int8",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[str, List[TranscriptSegment]]:
    """
    Transcribe audio using faster-whisper's BatchedInferencePipeline (4-8x faster
    than standard Whisper) with VAD filtering and sentence coalescing.
    """
    cpu_threads = max(1, (os.cpu_count() or 4))
    if progress_cb:
        progress_cb(
            f"Loading faster-whisper ({model_name}/{compute_type}, {cpu_threads} CPU threads)..."
        )

    model = WhisperModel(
        model_name,
        device="auto",
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )
    batched_model = BatchedInferencePipeline(model=model)

    if progress_cb:
        progress_cb(f"Running batched VAD transcription (batch_size={batch_size})...")

    segments_iter, info = batched_model.transcribe(
        str(audio_path),
        task=task,
        batch_size=batch_size,
        beam_size=1,
        vad_filter=True,
    )

    raw_segments: List[TranscriptSegment] = []
    for idx, seg in enumerate(segments_iter):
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
