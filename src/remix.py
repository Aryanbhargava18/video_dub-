"""
Stage 4 — Remix: place segments on timeline and mux into video.

Each synthesized segment is placed at its original timestamp on a silent
timeline, then the combined track replaces the video's audio via ffmpeg
with -c:v copy (zero video re-encoding).
"""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config
from .synthesize import SynthesizedSegment


def build_dubbed_audio_track(
    segments: list[SynthesizedSegment],
    total_duration: float,
    job_id: str,
    sample_rate: int = 24000,
) -> Path:
    """Lay all segments onto a single silent timeline at their original timestamps."""
    print("[remix] Building full-length dubbed audio track...")

    total_samples = int(total_duration * sample_rate) + sample_rate
    timeline = np.zeros(total_samples, dtype=np.float32)

    for seg in segments:
        audio, sr = sf.read(str(seg.audio_path), dtype="float32")
        if sr != sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)

        start_sample = int(seg.start * sample_rate)
        end_sample = start_sample + len(audio)

        if end_sample > len(timeline):
            audio = audio[: len(timeline) - start_sample]
            end_sample = len(timeline)

        # Overlap-add: if adjacent segments slightly overlap after stretching,
        # summing avoids abrupt cuts.
        timeline[start_sample:end_sample] += audio[: end_sample - start_sample]

    # Normalize to prevent clipping.
    peak = np.abs(timeline).max()
    if peak > 1.0:
        timeline = timeline / peak

    out_path = config.TEMP_DIR / f"{job_id}_dubbed_track.wav"
    sf.write(str(out_path), timeline, sample_rate)
    print(f"[remix] Dubbed audio track: {out_path.name}")
    return out_path


def swap_audio_into_video(
    original_video: Path,
    dubbed_audio: Path,
    output_path: Path,
) -> None:
    """Replace video's audio track. -c:v copy = no video re-encoding."""
    print(f"[remix] Muxing -> {output_path.name}")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(original_video),
        "-i", str(dubbed_audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", config.FFMPEG_AUDIO_CODEC,
        "-b:a", config.FFMPEG_AUDIO_BITRATE,
        "-shortest",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed:\n{result.stderr}")

    print(f"[remix] Saved: {output_path}")
