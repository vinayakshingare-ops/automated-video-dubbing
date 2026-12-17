"""Parallel time-aligned audio mixing and fast stream-copy video muxing."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
from typing import List, Tuple
from moviepy.editor import AudioFileClip, VideoFileClip
from pydub import AudioSegment
from .synthesizer import SynthesizedSegment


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


def build_aligned_audio_track(
    segments: List[SynthesizedSegment],
    total_duration_sec: float,
    work_dir: Path,
    output_audio_path: Path,
    max_workers: int = 6,
) -> Path:
    """
    Time-stretch segments in parallel with ffmpeg atempo, then overlay each clip
    at its original timestamp into a single master dubbed audio track.
    """
    total_ms = max(int(total_duration_sec * 1000), 1000)
    master_track = AudioSegment.silent(duration=total_ms, frame_rate=44100)
    stretched_dir = work_dir / "stretched"
    stretched_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_clip(idx: int, seg: SynthesizedSegment) -> Tuple[int, int, Path]:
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
        start_ms = max(0, int(seg.start * 1000))
        return idx, start_ms, clip_path

    prepared: List[Tuple[int, int, Path]] = []
    if segments:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(segments))) as pool:
            futures = [pool.submit(_prepare_clip, i, s) for i, s in enumerate(segments)]
            for fut in as_completed(futures):
                prepared.append(fut.result())

    prepared.sort(key=lambda item: item[0])
    for _, start_ms, clip_path in prepared:
        clip_audio = AudioSegment.from_file(str(clip_path))
        master_track = master_track.overlay(clip_audio, position=start_ms)

    master_track.export(str(output_audio_path), format="mp3", bitrate="192k")
    return output_audio_path


def merge_audio_with_video(
    video_path: Path,
    dubbed_audio_path: Path,
    output_video_path: Path,
) -> Path:
    """
    Replace the original video's audio track without re-encoding visuals (ffmpeg copy),
    falling back to MoviePy if stream-copy muxing fails on an exotic container.
    """
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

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
    try:
        subprocess.run(fast_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if output_video_path.exists() and output_video_path.stat().st_size > 0:
            return output_video_path
    except Exception:
        pass

    # Fallback to MoviePy re-muxing
    video_clip = VideoFileClip(str(video_path))
    audio_clip = AudioFileClip(str(dubbed_audio_path))
    try:
        if audio_clip.duration > video_clip.duration:
            audio_clip = audio_clip.subclip(0, video_clip.duration)
        final_clip = video_clip.set_audio(audio_clip)
        final_clip.write_videofile(
            str(output_video_path),
            codec="libx264",
            audio_codec="aac",
            temp_audiofile=str(output_video_path.parent / "temp_mux_audio.m4a"),
            remove_temp=True,
            logger=None,
        )
        final_clip.close()
    finally:
        audio_clip.close()
        video_clip.close()

    return output_video_path
