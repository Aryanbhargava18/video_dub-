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
