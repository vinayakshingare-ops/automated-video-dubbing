"""Memory-safe timeline audio assembly, sync validation, and FFprobe-verified video export."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
from typing import Callable, Dict, List, Optional, Tuple
import wave
import numpy as np
from pydub import AudioSegment
from .synthesizer import SynthesizedSegment

_TARGET_SAMPLE_RATE = 44100


def _build_atempo_chain(speed: float) -> str:
    """
    Build a valid ffmpeg atempo filter chain clamped to a natural range [0.90, 1.25].
    """
    clamped = max(0.90, min(1.25, speed))
    return f"atempo={clamped:.4f}"


def _time_stretch_clip(
    input_path: Path,
    output_path: Path,
    target_duration: float,
    actual_duration: float,
) -> Path:
    """Gently speed up a TTS clip (max 1.25x) so it fits naturally in its slot."""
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
    """Decode an audio clip into a 44.1kHz mono int16 numpy array."""
    seg = (
        AudioSegment.from_file(str(audio_path))
        .set_frame_rate(_TARGET_SAMPLE_RATE)
        .set_channels(1)
        .set_sample_width(2)
    )
    return np.frombuffer(seg.raw_data, dtype=np.int16).copy()


def _apply_smooth_fade(samples: np.ndarray, fade_ms: int = 20) -> np.ndarray:
    """Apply a short linear fade-in/out to prevent clicks at boundaries."""
    fade_samples = min(len(samples) // 4, int(_TARGET_SAMPLE_RATE * fade_ms / 1000))
    if fade_samples <= 1:
        return samples
    out = samples.astype(np.float32)
    ramp_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    ramp_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp_in
    out[-fade_samples:] *= ramp_out
    return np.clip(out, -32768, 32767).astype(np.int16)


def verify_timeline_audio_presence(
    master_pcm: np.ndarray,
    placed_intervals: List[Tuple[int, int, int]],
) -> List[int]:
    """
    Verify that every expected speech interval in the master timeline contains
    actual non-silent audio energy. Returns list of silent segment indices (if any).
    """
    silent_indices: List[int] = []
    for seg_idx, start_s, end_s in placed_intervals:
        if end_s <= start_s:
            silent_indices.append(seg_idx)
            continue
        chunk = master_pcm[start_s:end_s]
        if chunk.size == 0 or int(np.max(np.abs(chunk))) < 50:
            silent_indices.append(seg_idx)
    return silent_indices


def build_aligned_audio_track(
    segments: List[SynthesizedSegment],
    total_duration_sec: float,
    work_dir: Path,
    output_audio_path: Path,
    max_workers: int = 4,
) -> Path:
    """
    Assemble a full-length, zero-overlap dubbed audio track using a disk-backed
    NumPy memmap buffer (safe for 30-minute and 2-hour videos without RAM spikes).
    """
    stretched_dir = work_dir / "stretched"
    stretched_dir.mkdir(parents=True, exist_ok=True)

    # First pass: stretch clips in parallel (returns file paths, not huge arrays)
    def _stretch_one(idx: int, seg: SynthesizedSegment) -> Tuple[int, float, float, Path]:
        next_start = segments[idx + 1].start if idx + 1 < len(segments) else max(total_duration_sec, seg.end)
        available_window = max(0.30, next_start - seg.start)

        clip_path = seg.audio_path
        if seg.duration > available_window * 1.03:
            stretched_path = stretched_dir / f"seg_{seg.index:04d}_fit.mp3"
            clip_path = _time_stretch_clip(
                seg.audio_path,
                stretched_path,
                target_duration=available_window,
                actual_duration=seg.duration,
            )
        return idx, seg.start, available_window, clip_path

    stretched_items: List[Tuple[int, float, float, Path]] = []
    if segments:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(segments))) as pool:
            futures = [pool.submit(_stretch_one, i, s) for i, s in enumerate(segments)]
            for fut in as_completed(futures):
                stretched_items.append(fut.result())

    stretched_items.sort(key=lambda x: x[0])

    total_samples = max(
        int(max(total_duration_sec, 1.0) * _TARGET_SAMPLE_RATE),
        _TARGET_SAMPLE_RATE,
    )
    if stretched_items:
        last_start, last_win = stretched_items[-1][1], stretched_items[-1][2]
        total_samples = max(total_samples, int((last_start + last_win) * _TARGET_SAMPLE_RATE))

    memmap_path = work_dir / "master_pcm.dat"
    master_pcm = np.memmap(memmap_path, dtype=np.int16, mode="w+", shape=(total_samples,))
    master_pcm[:] = 0

    placed_intervals: List[Tuple[int, int, int]] = []
    try:
        for idx, start_sec, available_window, clip_path in stretched_items:
            samples = _decode_to_mono_int16(clip_path)
            if samples.size == 0:
                continue

            start_sample = max(0, int(start_sec * _TARGET_SAMPLE_RATE))
            max_samples = max(1, int(available_window * _TARGET_SAMPLE_RATE))
            trimmed = samples[:max_samples]
            trimmed = _apply_smooth_fade(trimmed, fade_ms=15)

            end_sample = min(total_samples, start_sample + len(trimmed))
            write_len = end_sample - start_sample
            if write_len > 0:
                master_pcm[start_sample:end_sample] = trimmed[:write_len]
                placed_intervals.append((segments[idx].index, start_sample, end_sample))

        master_pcm.flush()

        silent_segs = verify_timeline_audio_presence(master_pcm, placed_intervals)
        if silent_segs:
            print(
                f"[warn] Detected {len(silent_segs)} silent placed segment(s): {silent_segs[:10]}",
                flush=True,
            )

        # Stream memmap to WAV in 1M-sample chunks (constant low RAM)
        raw_wav = work_dir / "master_dubbed.wav"
        chunk_size = 1_000_000
        with wave.open(str(raw_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(_TARGET_SAMPLE_RATE)
            for pos in range(0, total_samples, chunk_size):
                wf.writeframes(master_pcm[pos : pos + chunk_size].tobytes())
    finally:
        del master_pcm
        if memmap_path.exists():
            memmap_path.unlink(missing_ok=True)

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


def validate_exported_video(video_path: Path) -> Dict[str, float]:
    """
    Validate exported MP4 using ffprobe: ensures both video and audio streams exist
    and their durations match within tolerance.
    """
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Exported video is missing or empty: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    probe = json.loads(res.stdout)
    streams = probe.get("streams", [])

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not video_streams:
        raise RuntimeError("FFprobe validation failed: output video has no video stream.")
    if not audio_streams:
        raise RuntimeError("FFprobe validation failed: output video has no audio stream.")

    v_dur = float(video_streams[0].get("duration") or probe.get("format", {}).get("duration") or 0.0)
    a_dur = float(audio_streams[0].get("duration") or probe.get("format", {}).get("duration") or 0.0)

    if v_dur <= 0 or a_dur <= 0:
        raise RuntimeError(f"FFprobe validation failed: invalid stream durations (video={v_dur}s, audio={a_dur}s).")

    tolerance = max(3.0, v_dur * 0.05)
    if abs(v_dur - a_dur) > tolerance:
        raise RuntimeError(
            f"FFprobe validation failed: audio/video duration mismatch (video={v_dur:.2f}s, audio={a_dur:.2f}s)."
        )

    return {
        "video_duration": v_dur,
        "audio_duration": a_dur,
        "width": int(video_streams[0].get("width") or 0),
        "height": int(video_streams[0].get("height") or 0),
    }


def merge_audio_with_video(
    video_path: Path,
    dubbed_audio_path: Path,
    output_video_path: Path,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Strip the original audio track (-map 0:v:0 -map 1:a:0), mux ONLY the dubbed
    English audio without re-encoding video (-c:v copy), and validate via FFprobe.
    """
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Stripping original audio (-map 0:v:0 -map 1:a:0) and muxing dubbed track...")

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

    stats = validate_exported_video(output_video_path)
    if progress_cb:
        progress_cb(
            f"Confirmed: original audio stripped | Validated {stats['width']}x{stats['height']} MP4 "
            f"(video={stats['video_duration']:.1f}s, audio={stats['audio_duration']:.1f}s)"
        )

    return output_video_path
