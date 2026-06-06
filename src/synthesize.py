"""
Stage 3 — Synthesize English TTS, time-fitted to original segment durations.

Two backends behind one interface:
  "edge" (default) — edge-tts, concurrent network calls with retry
  "xtts"           — Coqui XTTS-v2 voice cloning

Per-segment time-fitting is shared by both backends. English translations
run 10-20% longer/shorter per sentence than the source — unfitted, these
mismatches compound into visible desync on long videos.
"""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import edge_tts
import librosa
import numpy as np
import soundfile as sf

from . import config
from .transcribe import Segment


@dataclass
class SynthesizedSegment:
    start: float
    end: float
    audio_path: Path
    stretch_ratio: float   # 1.0 = no stretching applied


def synthesize_segments(
    segments: list[Segment],
    job_id: str,
    voice_mode: str = config.DEFAULT_VOICE_MODE,
    source_audio_path: Path | None = None,
    voice: str = config.DEFAULT_TTS_VOICE_FEMALE,
) -> list[SynthesizedSegment]:
    """Generate time-fitted English TTS audio for each segment."""
    if not segments:
        return []

    seg_dir = config.TEMP_DIR / f"{job_id}_segments"
    seg_dir.mkdir(exist_ok=True)

    if voice_mode == "edge":
        raw_paths = _synthesize_all_edge(segments, seg_dir, voice)
    elif voice_mode == "xtts":
        if source_audio_path is None:
            raise ValueError(
                "voice_mode='xtts' requires source_audio_path for speaker cloning."
            )
        raw_paths = _synthesize_all_xtts(segments, seg_dir, source_audio_path, job_id)
    else:
        raise ValueError(f"Unknown voice_mode: '{voice_mode}'")

    # Time-fit all segments (CPU-bound, parallelized across all cores).
    results = []
    total = len(segments)
    stretched_count = 0

    print("[synthesize] Time-fitting segments (multiprocessing)...")
    
    # ProcessPoolExecutor scales librosa's heavy CPU operations across all cores.
    with ProcessPoolExecutor() as executor:
        futures = []
        for i, seg in enumerate(segments):
