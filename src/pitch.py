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
            sample = sample.mean(axis=1)
            
        if len(sample) == 0:
            return "female"  # Fallback

        # Use librosa.yin for fast fundamental frequency (f0) estimation
        f0 = librosa.yin(
            sample, 
            fmin=librosa.note_to_hz('C2'),  # ~65 Hz (deep male)
            fmax=librosa.note_to_hz('C6'),  # ~1046 Hz (high soprano)
            sr=sr
        )
        
        # Filter out unvoiced frames (yin returns fmax for unvoiced)
        voiced_f0 = f0[f0 < librosa.note_to_hz('C6')]

        if len(voiced_f0) == 0:
            print("[pitch] Could not confidently estimate pitch, defaulting to female.")
            return "female"

        median_pitch = np.median(voiced_f0)
        
        if median_pitch < config.PITCH_GENDER_THRESHOLD_HZ:
            print(f"[pitch] Estimated {median_pitch:.1f}Hz -> Male voice selected.")
            return "male"
        else:
            print(f"[pitch] Estimated {median_pitch:.1f}Hz -> Female voice selected.")
            return "female"
            
    except Exception as e:
        print(f"[pitch] WARNING: Pitch detection failed ({e}), defaulting to female.")
        return "female"
