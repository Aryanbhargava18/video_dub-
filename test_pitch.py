import numpy as np
import soundfile as sf
from src import pitch
from pathlib import Path

# 100 Hz sine wave (male)
sr = 16000
t = np.linspace(0, 1, sr)
y = 0.5 * np.sin(2 * np.pi * 100 * t)
sf.write("male_test.wav", y, sr)

# 220 Hz sine wave (female)
