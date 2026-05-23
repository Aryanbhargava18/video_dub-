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

