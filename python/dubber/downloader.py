"""YouTube video & audio downloader powered by yt-dlp with Node.js EJS challenge solver."""

from pathlib import Path
import shutil
from typing import Callable, Dict, Optional
import yt_dlp


def download_youtube_video(
    url: str,
    work_dir: Path,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, str]:
    """
    Download the best MP4 video+audio stream from YouTube using yt-dlp.

    Supports optional `cookies_file` (e.g. exported `cookies.txt`) or
    `cookies_from_browser` (e.g. 'chrome', 'edge', 'brave', 'firefox') when
    YouTube requests sign-in verification.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(work_dir / "source_video.%(ext)s")

    def _hook(status: dict) -> None:
        if status.get("status") == "downloading" and progress_cb:
            pct = status.get("_percent_str", "").strip()
            if pct:
                progress_cb(f"Downloading video... {pct}")

    ydl_opts = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "progress_hooks": [_hook],
    }

    if shutil.which("node"):
        ydl_opts["js_runtimes"] = {"node": {}}
        ydl_opts["remote_components"] = ["ejs:github"]

    default_cookies = Path(__file__).resolve().parent.parent / "cookies.txt"
    active_cookies = cookies_file if (cookies_file and cookies_file.exists()) else (default_cookies if default_cookies.exists() else None)
    if active_cookies:
        ydl_opts["cookiefile"] = str(active_cookies)
    elif cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = ydl.prepare_filename(info)

        mp4_candidate = Path(downloaded_path).with_suffix(".mp4")
        final_path = mp4_candidate if mp4_candidate.exists() else Path(downloaded_path)

        return {
            "video_path": str(final_path),
            "title": info.get("title", "dubbed_video"),
            "duration": float(info.get("duration") or 0.0),
        }
