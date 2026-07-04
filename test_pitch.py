import numpy as np
import soundfile as sf
from src import pitch
from pathlib import Path

# 100 Hz sine wave (male)
sr = 16000
t = np.linspace(0, 1, sr)
