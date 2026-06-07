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
