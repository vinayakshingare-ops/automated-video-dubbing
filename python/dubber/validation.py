"""Dedicated end-to-end segment & export validation system."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Dict, List, Optional
from .synthesizer import SynthesizedSegment
from .timestamp_sync import TimelineSegment
from .transcriber import TranscriptSegment
from .translator import TranslatedSegment

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass
class SegmentValidationRecord:
    index: int
    start: float
    end: float
    transcribed: bool
    translated: bool
    tts_generated: bool
    audio_playable: bool
    audio_duration: float
    speed_applied: float
    needs_timing_review: bool
    error: Optional[str] = None


def _is_audio_playable(audio_path: Path) -> bool:
    """Verify via ffprobe that an audio clip has a valid, playable audio stream."""
    if not audio_path.exists() or audio_path.stat().st_size == 0:
        return False
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type,duration",
                "-of",
                "json",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0:
            return False
        data = json.loads(res.stdout or "{}")
        return len(data.get("streams", [])) > 0
    except Exception:
        return False


def validate_pipeline_segments(
    transcribed: List[TranscriptSegment],
    translated: List[TranslatedSegment],
    synthesized: List[SynthesizedSegment],
    timeline: List[TimelineSegment],
    target_lang: str = "en",
    verify_playable_files: bool = True,
) -> Dict[str, object]:
    """
    Validate every segment across Transcription -> Translation -> TTS -> Playability -> Sync.
    """
    tr_by_idx = {t.index: t for t in translated}
    syn_by_idx = {s.index: s for s in synthesized}
    tl_by_idx = {e.index: e for e in timeline}

    records: List[SegmentValidationRecord] = []
    failed_count = 0
    review_count = 0

    for seg in transcribed:
        tr = tr_by_idx.get(seg.index)
        syn = syn_by_idx.get(seg.index)
        tl = tl_by_idx.get(seg.index)

        has_transcribed = bool(seg.text and seg.text.strip()) and seg.end > seg.start
        has_translated = bool(
            tr
            and tr.translated_text
            and tr.translated_text.strip()
            and (target_lang.lower() == "hi" or not _DEVANAGARI_RE.search(tr.translated_text))
        )
        has_tts = bool(syn and syn.audio_path.exists() and syn.audio_path.stat().st_size > 0)
        playable = _is_audio_playable(syn.audio_path) if (has_tts and verify_playable_files) else has_tts

        needs_review = bool(tl.needs_timing_review) if tl else False
        speed = float(tl.speed_applied) if tl else 1.0
        dur = float(syn.duration) if syn else 0.0

        err = None
        if not has_transcribed:
            err = "missing_or_invalid_transcription"
        elif not has_translated:
            err = "missing_or_untranslated_text"
        elif not has_tts or not playable:
            err = "missing_or_unplayable_tts_audio"

        if err:
            failed_count += 1
        if needs_review:
            review_count += 1

        records.append(
            SegmentValidationRecord(
                index=seg.index,
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                transcribed=has_transcribed,
                translated=has_translated,
                tts_generated=has_tts,
                audio_playable=playable,
                audio_duration=round(dur, 3),
                speed_applied=round(speed, 3),
                needs_timing_review=needs_review,
                error=err,
            )
        )

    return {
        "total_segments": len(transcribed),
        "valid_segments": len(transcribed) - failed_count,
        "failed_segments": failed_count,
        "flagged_for_timing_review": review_count,
        "records": [asdict(r) for r in records],
    }
