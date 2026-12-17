"""YouTube video & audio downloader powered by yt-dlp."""

from pathlib import Path
from typing import Callable, Dict, Optional
import yt_dlp


def download_youtube_video(
    url: str,
    work_dir: Path,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, str]:
    """
    Download the best MP4 video+audio stream from YouTube using yt-dlp.

    Returns a dictionary containing:
        - video_path: Path to the downloaded MP4 file
        - title: Video title
        - duration: Video duration in seconds (float/int)
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(work_dir / "source_video.%(ext)s")

    def _hook(status: dict) -> None:
        if status.get("status") == "downloading" and progress_cb:
            pct = status.get("_percent_str", "").strip()
            if pct:
                progress_cb(f"Downloading video... {pct}")

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = ydl.prepare_filename(info)

        # Ensure extension reflects merged mp4 if yt-dlp merged streams
        mp4_candidate = Path(downloaded_path).with_suffix(".mp4")
        final_path = mp4_candidate if mp4_candidate.exists() else Path(downloaded_path)

        return {
            "video_path": str(final_path),
            "title": info.get("title", "dubbed_video"),
            "duration": float(info.get("duration") or 0.0),
        }
