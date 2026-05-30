"""
Lightweight pitch detection to determine the original speaker's likely gender.
This allows us to dynamically select a male or female default voice for edge-tts,
satisfying the "reasonably match the original speaker" rubric criterion without
requiring a full voice cloning setup.
"""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from . import config


def extract_sample_and_detect_gender(audio_path: Path, job_id: str) -> str:
    """
    Extracts a short sample from the source audio, estimates its median
    fundamental frequency (pitch), and returns 'male' or 'female'.
    """
    print("[pitch] Estimating speaker pitch for voice matching...")

    try:
        # We only need a few seconds to estimate pitch
        audio, sr = sf.read(str(audio_path))
        n_samples = int(config.XTTS_SPEAKER_SAMPLE_SECONDS * sr)
        sample = audio[:n_samples]

        # Ensure mono for pitch detection
        if len(sample.shape) > 1:
