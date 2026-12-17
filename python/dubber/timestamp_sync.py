"""Intelligent timestamp synchronization, natural shortening & conflict resolution."""

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from typing import List

_CONTRACTION_MAP = [
    (r"\b[Ii]t is\b", "it's"),
    (r"\b[Tt]hat is\b", "that's"),
    (r"\b[Ww]e are\b", "we're"),
    (r"\b[Tt]hey are\b", "they're"),
    (r"\b[Yy]ou are\b", "you're"),
    (r"\b[Ii] am\b", "I'm"),
    (r"\b[Cc]annot\b", "can't"),
    (r"\b[Dd]o not\b", "don't"),
    (r"\b[Dd]oes not\b", "doesn't"),
    (r"\b[Ww]ill not\b", "won't"),
]

_FILLER_PHRASES = [
    r"\bactually,?\s*",
    r"\bbasically,?\s*",
    r"\bin fact,?\s*",
    r"\byou know,?\s*",
    r"\bto be honest,?\s*",
]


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
    needs_timing_review: bool = False


def shorten_english_naturally(text: str) -> str:
    """
    Naturally tighten English phrasing (contractions + filler removal) before
    resorting to speed adjustments, preserving core meaning.
    """
    out = (text or "").strip()
    for pat in _FILLER_PHRASES:
        out = re.sub(pat, "", out, flags=re.IGNORECASE)
    for pat, repl in _CONTRACTION_MAP:
        out = re.sub(pat, repl, out)
    out = re.sub(r"\s+", " ", out).strip()
    return out if out else text


def adjust_audio_speed(input_file: Path, output_file: Path, speed: float) -> Path:
    """
    Adjust audio playback speed gently using FFmpeg's atempo filter ([0.90, 1.25]).
    """
    ratio = max(0.90, min(1.25, float(speed)))
    if abs(ratio - 1.0) <= 0.03:
        return input_file

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_file),
            "-filter:a",
            f"atempo={ratio:.4f}",
            "-vn",
            str(output_file),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_file


def split_long_sentence(text: str, max_chars: int = 120) -> List[str]:
    """Split an overly long translated sentence along natural clause boundaries."""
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
    max_natural_speed: float = 1.25,
) -> List[TimelineSegment]:
    """
    Compute non-overlapping placed_start, placed_end, and speed_applied (max 1.25x).
    Flags segments with `needs_timing_review=True` if even at max natural speed they
    exceed the available gap before the next segment.
    """
    if not segments:
        return []

    resolved: List[TimelineSegment] = []
    prev_end = 0.0

    for idx, seg in enumerate(segments):
        placed_start = max(0.0, seg.start, prev_end)
        next_orig_start = (
            segments[idx + 1].start
            if idx + 1 < len(segments)
            else max(total_duration_sec, placed_start + seg.original_duration)
        )
        available_dur = max(0.35, next_orig_start - placed_start)

        needs_review = False
        if seg.original_duration <= available_dur:
            speed = 1.0
            placed_end = placed_start + seg.original_duration
        else:
            needed_speed = seg.original_duration / available_dur
            speed = min(max_natural_speed, max(1.0, needed_speed))
            adjusted_dur = seg.original_duration / speed
            if adjusted_dur > available_dur + 0.15:
                needs_review = True
            placed_end = placed_start + min(available_dur, adjusted_dur)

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
                needs_timing_review=needs_review,
            )
        )

    return resolved
