"""Silero VAD speech interval detection & transcription coverage validation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import wave
import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from .transcriber import TranscriptSegment


@dataclass
class SpeechInterval:
    start: float
    end: float


def detect_speech_intervals_silero(
    wav_path: Path,
    threshold: float = 0.45,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 400,
) -> List[SpeechInterval]:
    """
    Run Silero VAD (ONNX, MIT License) on a 16kHz mono WAV file to identify
    genuine speech intervals vs natural pauses.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sr != 16000:
        raise ValueError(f"Silero VAD expects 16kHz WAV, got {sr}Hz")

    audio = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0)
    model = load_silero_vad(onnx=True)
    timestamps = get_speech_timestamps(
        audio,
        model,
        sampling_rate=16000,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        return_seconds=True,
    )
    return [SpeechInterval(start=float(t["start"]), end=float(t["end"])) for t in timestamps]


def validate_transcription_against_vad(
    vad_intervals: List[SpeechInterval],
    segments: List[TranscriptSegment],
    min_uncovered_sec: float = 2.0,
) -> Dict[str, object]:
    """
    Compare Silero VAD speech intervals against transcribed segments to detect
    any long speech regions missed by Whisper.
    """
    uncovered: List[Tuple[float, float]] = []
    for vad in vad_intervals:
        vad_dur = vad.end - vad.start
        if vad_dur < min_uncovered_sec:
            continue
        covered_dur = sum(
            max(0.0, min(vad.end, seg.end) - max(vad.start, seg.start))
            for seg in segments
        )
        if covered_dur < vad_dur * 0.25:
            uncovered.append((round(vad.start, 2), round(vad.end, 2)))

    return {
        "vad_speech_intervals": len(vad_intervals),
        "transcribed_segments": len(segments),
        "uncovered_speech_regions": uncovered,
    }
