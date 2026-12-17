"""Intelligent timestamp synchronization & non-overlapping timeline management."""

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from typing import List


@dataclass
class TimelineSegment:
    index: int
    start: float
    end: float
    speaker: str
    voice: str
    audio_file: Path
    original_duration: float
    placed_start: float = 0.0
    placed_end: float = 0.0
    speed_applied: float = 1.0


def adjust_audio_speed(input_file: Path, output_file: Path, speed: float) -> Path:
    """
    Adjust audio playback speed using FFmpeg's atempo filter.
    Chains filters cleanly if speed > 2.0 or < 0.5 while clamping safely.
    """
    ratio = max(0.85, min(1.35, float(speed)))
    if abs(ratio - 1.0) <= 0.03:
        return input_file

    filters: List[str] = []
    remaining = ratio
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.4f}")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_file),
            "-filter:a",
            ",".join(filters),
            "-vn",
            str(output_file),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_file


def split_long_sentence(text: str, max_chars: int = 120) -> List[str]:
    """
    Split an overly long translated sentence into natural clause-level chunks
    along punctuation or conjunction boundaries instead of extreme speedups.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    clauses = re.split(r"(?<=[,;:])\s+|\s+(?=(?:and|but|so|because|while|which)\b)", cleaned)
    chunks: List[str] = []
    current = ""
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        if current and len(current) + 1 + len(clause) > max_chars:
            chunks.append(current)
            current = clause
        else:
            current = f"{current} {clause}".strip() if current else clause
    if current:
        chunks.append(current)
    return chunks


def resolve_timeline_conflicts(
    segments: List[TimelineSegment],
    total_duration_sec: float,
    max_natural_speed: float = 1.35,
) -> List[TimelineSegment]:
    """
    Compute non-overlapping placed_start, placed_end, and speed_applied for every
    segment so no segment ever overlaps the previous one or disappears.
    """
    if not segments:
        return []

    resolved: List[TimelineSegment] = []
    prev_end = 0.0

    for idx, seg in enumerate(segments):
        placed_start = max(0.0, seg.start, prev_end)
        next_orig_start = segments[idx + 1].start if idx + 1 < len(segments) else max(total_duration_sec, placed_start + seg.original_duration)

        # Available window borrows trailing silence up to next segment's start
        available_dur = max(0.35, next_orig_start - placed_start)

        if seg.original_duration <= available_dur:
            speed = 1.0
            placed_end = placed_start + seg.original_duration
        else:
            needed_speed = seg.original_duration / available_dur
            speed = min(max_natural_speed, max(1.0, needed_speed))
            adjusted_dur = seg.original_duration / speed
            # Allow slight spillover only if needed to avoid clipping speech
            placed_end = placed_start + min(available_dur if speed >= needed_speed else adjusted_dur, adjusted_dur)

        prev_end = placed_end
        resolved.append(
            TimelineSegment(
                index=seg.index,
                start=seg.start,
                end=seg.end,
                speaker=seg.speaker,
                voice=seg.voice,
                audio_file=seg.audio_file,
                original_duration=seg.original_duration,
                placed_start=placed_start,
                placed_end=placed_end,
                speed_applied=speed,
            )
        )

    return resolved
