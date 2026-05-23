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


