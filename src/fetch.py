"""Stage 1 — Download video via yt-dlp and extract audio for Whisper."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import yt_dlp

from . import config


@dataclass
class FetchResult:
    video_path: Path
    audio_path: Path
    title: str
    duration_seconds: float


def download_video(url: str, job_id: str) -> FetchResult:
    """Download best-quality video and extract 16kHz mono WAV for Whisper."""
    video_out = config.TEMP_DIR / f"{job_id}_source.mp4"

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": str(video_out),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_progress_hook],
    }

    print(f"[fetch] Downloading: {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    # yt-dlp may adjust extension during merge.
    if not video_out.exists():
        candidates = list(config.TEMP_DIR.glob(f"{job_id}_source.*"))
