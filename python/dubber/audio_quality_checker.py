"""Audio timeline quality checker & unexpected silent-gap detector."""

from pathlib import Path
from typing import Dict, List, Tuple
from .synthesizer import SynthesizedSegment
from .translator import TranslatedSegment


def check_synthesized_coverage(
    expected_segments: List[TranslatedSegment],
    synthesized_segments: List[SynthesizedSegment],
) -> Dict[str, object]:
    """
    Verify every expected translated segment has a valid, non-empty TTS file
    and detect any missing or zero-duration audio clips.
    """
    syn_by_idx = {s.index: s for s in synthesized_segments}
    missing_indices: List[int] = []
    invalid_duration_indices: List[int] = []

    for seg in expected_segments:
        syn = syn_by_idx.get(seg.index)
        if syn is None or not syn.audio_path.exists() or syn.audio_path.stat().st_size == 0:
            missing_indices.append(seg.index)
        elif syn.duration <= 0.05:
            invalid_duration_indices.append(seg.index)

    return {
        "expected_count": len(expected_segments),
        "synthesized_count": len(synthesized_segments),
        "missing_indices": missing_indices,
        "invalid_duration_indices": invalid_duration_indices,
    }


def detect_unexpected_gaps(
    synthesized_segments: List[SynthesizedSegment],
    total_duration_sec: float,
    max_expected_gap_sec: float = 8.0,
) -> List[Tuple[float, float, float]]:
    """
    Report any large silent gaps (> max_expected_gap_sec) between consecutive
    synthesized speech segments for diagnostic auditing.
    """
    if not synthesized_segments:
        return [(0.0, total_duration_sec, total_duration_sec)]

    gaps: List[Tuple[float, float, float]] = []
    ordered = sorted(synthesized_segments, key=lambda s: s.start)

    if ordered[0].start > max_expected_gap_sec:
        gaps.append((0.0, round(ordered[0].start, 2), round(ordered[0].start, 2)))

    for i in range(len(ordered) - 1):
        cur_end = ordered[i].start + ordered[i].duration
        nxt_start = ordered[i + 1].start
        gap = nxt_start - cur_end
        if gap > max_expected_gap_sec:
            gaps.append((round(cur_end, 2), round(nxt_start, 2), round(gap, 2)))

    return gaps
