"""Zero-overlap NumPy PCM audio assembly and strict audio-stripped video muxing."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
from typing import Callable, List, Optional, Tuple
import wave
import numpy as np
from pydub import AudioSegment
from .synthesizer import SynthesizedSegment

_TARGET_SAMPLE_RATE = 44100


def _build_atempo_chain(speed: float) -> str:
    """
    Build a valid ffmpeg atempo filter chain for any speed ratio.
    Chains multiple atempo filters if ratio > 2.0 (ffmpeg limit per stage).
    """
    ratio = max(0.75, min(3.0, speed))
    filters: List[str] = []
    while ratio > 2.0:
        filters.append("atempo=2.0")
        ratio /= 2.0
    filters.append(f"atempo={ratio:.4f}")
    return ",".join(filters)


def _time_stretch_clip(
    input_path: Path,
    output_path: Path,
    target_duration: float,
    actual_duration: float,
) -> Path:
    """Speed up a TTS clip so it fits strictly inside its available timestamp slot."""
    if actual_duration <= 0.05 or target_duration <= 0.05:
        return input_path

    ratio = actual_duration / target_duration
    if ratio <= 1.03:
        return input_path

    filter_str = _build_atempo_chain(ratio)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-filter:a",
        filter_str,
        "-vn",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path


def _decode_to_mono_int16(audio_path: Path) -> np.ndarray:
    """Decode an audio clip into a normalized 44.1kHz mono int16 numpy array."""
    seg = (
        AudioSegment.from_file(str(audio_path))
        .set_frame_rate(_TARGET_SAMPLE_RATE)
        .set_channels(1)
        .set_sample_width(2)
    )
    return np.frombuffer(seg.raw_data, dtype=np.int16)


def build_aligned_audio_track(
    segments: List[SynthesizedSegment],
    total_duration_sec: float,
    work_dir: Path,
    output_audio_path: Path,
    max_workers: int = 6,
) -> Path:
    """
    Time-stretch segments in parallel and place each clip at its exact timestamp
    with zero overlap (hard-capped to `next_start`, padding any remaining gap with silence).
    """
    stretched_dir = work_dir / "stretched"
    stretched_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_clip(idx: int, seg: SynthesizedSegment) -> Tuple[int, int, int, np.ndarray]:
        next_start = segments[idx + 1].start if idx + 1 < len(segments) else max(total_duration_sec, seg.end)
        available_window = max(0.25, next_start - seg.start)

        clip_path = seg.audio_path
        if seg.duration > available_window:
            stretched_path = stretched_dir / f"seg_{seg.index:04d}_fit.mp3"
            clip_path = _time_stretch_clip(
                seg.audio_path,
                stretched_path,
                target_duration=available_window,
                actual_duration=seg.duration,
            )

        samples = _decode_to_mono_int16(clip_path)
        start_sample = max(0, int(seg.start * _TARGET_SAMPLE_RATE))
        max_samples = max(1, int(available_window * _TARGET_SAMPLE_RATE))
        # Trim any tiny rounding tail so it never overlaps the next segment
        trimmed = samples[:max_samples]
        return idx, start_sample, start_sample + len(trimmed), trimmed

    prepared: List[Tuple[int, int, int, np.ndarray]] = []
    if segments:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(segments))) as pool:
            futures = [pool.submit(_prepare_clip, i, s) for i, s in enumerate(segments)]
            for fut in as_completed(futures):
                prepared.append(fut.result())

    max_end_sample = max(
        [int(total_duration_sec * _TARGET_SAMPLE_RATE)]
        + [end_sample for _, _, end_sample, _ in prepared]
        + [_TARGET_SAMPLE_RATE]
    )

    # Pre-allocated silence buffer; direct slice assignment guarantees zero overlap
    master_pcm = np.zeros(max_end_sample, dtype=np.int16)
    for _, start_sample, end_sample, arr in prepared:
        master_pcm[start_sample:end_sample] = arr

    raw_wav = work_dir / "master_dubbed.wav"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_TARGET_SAMPLE_RATE)
        wf.writeframes(master_pcm.tobytes())

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_wav),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "192k",
        str(output_audio_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_audio_path


def merge_audio_with_video(
    video_path: Path,
    dubbed_audio_path: Path,
    output_video_path: Path,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Completely strip the original audio track from `video_path` (-map 0:v:0 -map 1:a:0)
    and mux ONLY the newly synthesized dubbed audio track without re-encoding visuals.
    """
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Stripping original audio track (-map 0:v:0) and muxing dubbed audio only...")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(dubbed_audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if progress_cb:
        progress_cb("Confirmed: original audio stripped; final video contains dubbed audio track only.")

    return output_video_path
