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
y2 = 0.5 * np.sin(2 * np.pi * 220 * t)
sf.write("female_test.wav", y2, sr)

print(pitch.extract_sample_and_detect_gender(Path("male_test.wav"), "test1"))
print(pitch.extract_sample_and_detect_gender(Path("female_test.wav"), "test2"))
