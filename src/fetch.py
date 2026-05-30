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
        if not candidates:
            raise FileNotFoundError(
                f"yt-dlp reported success but no file found for job {job_id}"
            )
        video_out = candidates[0]

    audio_out = config.TEMP_DIR / f"{job_id}_audio.wav"
    _extract_audio(video_out, audio_out)

    duration = float(info.get("duration", 0))
    title = info.get("title", "unknown")
    print(f"[fetch] Done — '{title}' ({duration / 60:.1f} min)")

    return FetchResult(
        video_path=video_out,
        audio_path=audio_out,
        title=title,
        duration_seconds=duration,
    )


def _extract_audio(video_path: Path, audio_out: Path) -> None:
    """Extract 16kHz mono WAV — Whisper's expected input format."""
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(audio_out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed:\n{result.stderr}")


def _progress_hook(d: dict) -> None:
    if d["status"] == "downloading":
        pct = d.get("_percent_str", "?").strip()
        speed = d.get("_speed_str", "?").strip()
        print(f"\r[fetch] {pct} at {speed}", end="", flush=True)
    elif d["status"] == "finished":
        print("\r[fetch] Download complete, merging...          ")
