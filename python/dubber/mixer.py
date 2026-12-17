"""Time-aligned audio mixing and video muxing using ffmpeg & moviepy."""

from pathlib import Path
from typing import List
import subprocess
from moviepy.editor import AudioFileClip, VideoFileClip
from pydub import AudioSegment
from .synthesizer import SynthesizedSegment


def _build_atempo_chain(speed: float) -> str:
    """
    Build a valid ffmpeg atempo filter chain.
    ffmpeg's atempo supports [0.5, 2.0] per filter instance.
    """
    clamped = max(0.75, min(1.5, speed))
    return f"atempo={clamped:.4f}"


def _time_stretch_clip(input_path: Path, output_path: Path, target_duration: float, actual_duration: float) -> Path:
    """Speed up or slow down a TTS clip slightly so it fits its original timestamp slot."""
    if actual_duration <= 0.05 or target_duration <= 0.05:
        return input_path

    ratio = actual_duration / target_duration
    # Only stretch if difference is noticeable (>8%)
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
) -> Path:
    """
    Place each synthesized segment at its original timestamp, applying gentle
    atempo speed matching when a segment would overflow into the next line.
    """
    total_ms = max(int(total_duration_sec * 1000), 1000)
    master_track = AudioSegment.silent(duration=total_ms, frame_rate=44100)
    stretched_dir = work_dir / "stretched"
    stretched_dir.mkdir(parents=True, exist_ok=True)

    for idx, seg in enumerate(segments):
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

        clip_audio = AudioSegment.from_file(str(clip_path))
        start_ms = max(0, int(seg.start * 1000))
        master_track = master_track.overlay(clip_audio, position=start_ms)

    master_track.export(str(output_audio_path), format="mp3", bitrate="192k")
    return output_audio_path


def merge_audio_with_video(
    video_path: Path,
    dubbed_audio_path: Path,
    output_video_path: Path,
) -> Path:
    """Replace the original video's audio track with the dubbed audio track using MoviePy."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    video_clip = VideoFileClip(str(video_path))
    audio_clip = AudioFileClip(str(dubbed_audio_path))

    try:
        # Match audio duration to video duration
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
