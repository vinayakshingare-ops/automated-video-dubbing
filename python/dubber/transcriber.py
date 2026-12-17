"""Speech transcription with segment-level timestamps using OpenAI Whisper."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import subprocess
import whisper


@dataclass
class TranscriptSegment:
    index: int
    start: float
    end: float
    text: str


def extract_audio_wav(video_path: Path, output_wav: Path) -> Path:
    """Extract 16kHz mono WAV audio from video for reliable Whisper transcription."""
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


def transcribe_audio(
    audio_path: Path,
    model_name: str = "base",
    task: str = "transcribe",
) -> Tuple[str, List[TranscriptSegment]]:
    """
    Transcribe (or directly translate to English if task='translate') using Whisper.

    Returns:
        (detected_language_code, list_of_TranscriptSegment)
    """
    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path), task=task, verbose=False)

    detected_lang = result.get("language", "unknown")
    segments: List[TranscriptSegment] = []

    for idx, seg in enumerate(result.get("segments", [])):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                index=idx,
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=text,
            )
        )

    return detected_lang, segments
