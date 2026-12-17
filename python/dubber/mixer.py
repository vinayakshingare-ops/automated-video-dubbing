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
from .timestamp_sync import TimelineSegment, adjust_audio_speed, resolve_timeline_conflicts

_TARGET_SAMPLE_RATE = 44100


def _decode_to_mono_int16(audio_path: Path) -> np.ndarray:
    """Decode an audio clip into a 44.1kHz mono int16 numpy array (closing file cleanly)."""
    fmt = audio_path.suffix.lstrip(".").lower() or "mp3"
    with open(audio_path, "rb") as fh:
        seg = (
            AudioSegment.from_file(fh, format=fmt)
            .set_frame_rate(_TARGET_SAMPLE_RATE)
            .set_channels(1)
            .set_sample_width(2)
        )
    return np.frombuffer(seg.raw_data, dtype=np.int16).copy()


def _apply_smooth_fade(samples: np.ndarray, fade_ms: int = 15) -> np.ndarray:
    """Apply a short linear fade-in/out to prevent boundary clicks."""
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
    Verify every placed speech interval has actual non-silent audio energy.
    Returns list of silent segment indices (if any).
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
    return_timeline: bool = False,
):
    """
    Resolve timeline conflicts, gently time-stretch segments where needed, and
    stream into a disk-backed NumPy memmap timeline (safe for 2-hour videos).
    """
    stretched_dir = work_dir / "stretched"
    stretched_dir.mkdir(parents=True, exist_ok=True)

    timeline_input = [
        TimelineSegment(
            index=s.index,
            start=s.start,
            end=s.end,
            speaker=s.speaker,
            voice=s.voice,
            audio_file=s.audio_path,
            original_duration=s.duration,
        )
        for s in segments
    ]
    resolved_timeline = resolve_timeline_conflicts(
        timeline_input,
        total_duration_sec=total_duration_sec,
        max_natural_speed=1.25,
    )

    def _stretch_one(entry: TimelineSegment) -> Tuple[TimelineSegment, Path]:
        clip_path = entry.audio_file
        if entry.speed_applied > 1.03:
            out_fit = stretched_dir / f"seg_{entry.index:04d}_fit.mp3"
            clip_path = adjust_audio_speed(entry.audio_file, out_fit, entry.speed_applied)
        return entry, clip_path

    stretched_items: List[Tuple[TimelineSegment, Path]] = []
    if resolved_timeline:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(resolved_timeline))) as pool:
            futures = [pool.submit(_stretch_one, entry) for entry in resolved_timeline]
            for fut in as_completed(futures):
                stretched_items.append(fut.result())

    stretched_items.sort(key=lambda item: item[0].index)

    max_placed_end = max([e.placed_end for e, _ in stretched_items] + [total_duration_sec, 1.0])
    total_samples = int(max_placed_end * _TARGET_SAMPLE_RATE) + _TARGET_SAMPLE_RATE

    memmap_path = work_dir / "master_pcm.dat"
    master_pcm = np.memmap(memmap_path, dtype=np.int16, mode="w+", shape=(total_samples,))
    master_pcm[:] = 0

    placed_intervals: List[Tuple[int, int, int]] = []
    try:
        for entry, clip_path in stretched_items:
            samples = _decode_to_mono_int16(clip_path)
            if samples.size == 0:
                continue

            start_sample = max(0, int(entry.placed_start * _TARGET_SAMPLE_RATE))
            slot_samples = max(1, int((entry.placed_end - entry.placed_start) * _TARGET_SAMPLE_RATE))
            # Respect resolved non-overlapping end while applying smooth 15ms fade
            clip_slice = _apply_smooth_fade(samples[:slot_samples], fade_ms=15)

            end_sample = min(total_samples, start_sample + len(clip_slice))
            write_len = end_sample - start_sample
            if write_len > 0:
                master_pcm[start_sample:end_sample] = clip_slice[:write_len]
                placed_intervals.append((entry.index, start_sample, end_sample))

        master_pcm.flush()

        if placed_intervals and int(np.max(np.abs(master_pcm))) < 50:
            raise RuntimeError("Master dubbed audio track is completely silent.")

        silent_segs = verify_timeline_audio_presence(master_pcm, placed_intervals)
        if silent_segs:
            print(
                f"[warn] Detected {len(silent_segs)} silent placed segment(s): {silent_segs[:10]}",
                flush=True,
            )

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

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_wav),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_audio_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if return_timeline:
        return output_audio_path, resolved_timeline
    return output_audio_path


def validate_exported_video(video_path: Path) -> Dict[str, float]:
    """
    Validate exported MP4 via FFprobe: ensures video & audio streams exist,
    durations match within tolerance, and audio is not accidentally full-length silence.
    """
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Exported video is missing or empty: {video_path}")

    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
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

    # Confirm the final audio track is not full-length silence using volumedetect
    vol_res = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(video_path),
            "-af",
            "volumedetect",
            "-vn",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if "max_volume: -91.0 dB" in vol_res.stderr or "max_volume: -inf dB" in vol_res.stderr:
        raise RuntimeError("FFprobe/FFmpeg validation failed: exported audio stream is completely silent.")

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
    preserve_bg_music: bool = False,
    bg_volume: float = 0.14,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Combine dubbed English audio with the original video stream (-c:v copy).
    By default strips the original audio completely (-map 0:v:0 -map 1:a:0).
    When `preserve_bg_music=True`, attenuates center vocals and sidechain-ducks
    original ambience underneath the dubbed English voice.
    """
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    if preserve_bg_music:
        if progress_cb:
            progress_cb("Attenuating original speech and sidechain-ducking background ambience...")
        filter_complex = (
            f"[0:a]stereotools=mlev=0.25:slev=1.0,volume={bg_volume:.2f}[bg_raw];"
            "[1:a]asplit=2[fg][fg_sc];"
            "[bg_raw][fg_sc]sidechaincompress=threshold=0.02:ratio=12:attack=20:release=250[bg_ducked];"
            "[bg_ducked][fg]amix=inputs=2:duration=first:normalize=0[aout]"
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
            stats = validate_exported_video(output_video_path)
            if progress_cb:
                progress_cb(
                    f"Exported with ducked background ambience | {stats['width']}x{stats['height']} MP4 "
                    f"(video={stats['video_duration']:.1f}s, audio={stats['audio_duration']:.1f}s)"
                )
            return output_video_path
        except Exception:
            pass

    if progress_cb:
        progress_cb("Stripping original audio (-map 0:v:0 -map 1:a:0) and muxing dubbed track...")

    subprocess.run(
        [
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
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    stats = validate_exported_video(output_video_path)
    if progress_cb:
        progress_cb(
            f"Confirmed: original audio stripped | Validated {stats['width']}x{stats['height']} MP4 "
            f"(video={stats['video_duration']:.1f}s, audio={stats['audio_duration']:.1f}s)"
        )

    return output_video_path
