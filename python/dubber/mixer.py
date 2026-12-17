"""O(N) NumPy PCM audio mixing and fast FFmpeg stream-copy video muxing."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
from typing import List, Tuple
import wave
import numpy as np
from pydub import AudioSegment
from .synthesizer import SynthesizedSegment

_TARGET_SAMPLE_RATE = 44100


def _build_atempo_chain(speed: float) -> str:
    """Build a valid ffmpeg atempo filter chain clamped for natural speech."""
    clamped = max(0.75, min(1.5, speed))
    return f"atempo={clamped:.4f}"


def _time_stretch_clip(
    input_path: Path,
    output_path: Path,
    target_duration: float,
    actual_duration: float,
) -> Path:
    """Speed up or slow down a TTS clip slightly so it fits its original timestamp slot."""
    if actual_duration <= 0.05 or target_duration <= 0.05:
        return input_path

    ratio = actual_duration / target_duration
    if 0.92 <= ratio <= 1.08:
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
    Time-stretch segments in parallel with ffmpeg atempo, then place all clips into
    a pre-allocated NumPy PCM buffer in O(N) time (< 1s for hundreds of clips).
    """
    stretched_dir = work_dir / "stretched"
    stretched_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_clip(idx: int, seg: SynthesizedSegment) -> Tuple[int, int, np.ndarray]:
        next_start = segments[idx + 1].start if idx + 1 < len(segments) else total_duration_sec
        available_window = max(seg.end - seg.start, next_start - seg.start, 0.25)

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
        return idx, start_sample, samples

    prepared: List[Tuple[int, int, np.ndarray]] = []
    if segments:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(segments))) as pool:
            futures = [pool.submit(_prepare_clip, i, s) for i, s in enumerate(segments)]
            for fut in as_completed(futures):
                prepared.append(fut.result())

    max_end_sample = max(
        [int(total_duration_sec * _TARGET_SAMPLE_RATE)]
        + [start + len(arr) for _, start, arr in prepared]
        + [_TARGET_SAMPLE_RATE]
    )

    master_pcm = np.zeros(max_end_sample, dtype=np.int32)
    for _, start_sample, arr in prepared:
        end_sample = start_sample + len(arr)
        master_pcm[start_sample:end_sample] += arr.astype(np.int32)

    clipped_pcm = np.clip(master_pcm, -32768, 32767).astype(np.int16)

    raw_wav = work_dir / "master_dubbed.wav"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_TARGET_SAMPLE_RATE)
        wf.writeframes(clipped_pcm.tobytes())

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
    bg_volume: float = 0.12,
) -> Path:
    """
    Mux the dubbed audio track into the original video without re-encoding visuals.
    When `bg_volume > 0`, mixes a subtle bed of the original audio underneath the
    dubbed voice so music and ambient energy are preserved.
    """
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if bg_volume > 0.0:
        filter_complex = (
            f"[0:a]volume={bg_volume:.2f}[bg];"
            "[1:a]volume=1.0[fg];"
            "[bg][fg]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dubbed_audio_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_video_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if output_video_path.exists() and output_video_path.stat().st_size > 0:
                return output_video_path
        except Exception:
            pass

    # Pure dubbed audio replacement (no original audio stream or amix fallback)
    fast_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(dubbed_audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        str(output_video_path),
    ]
    subprocess.run(fast_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_video_path
