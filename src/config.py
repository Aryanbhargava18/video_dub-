"""Central configuration — every tunable in one place."""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMP_DIR = PROJECT_ROOT / "temp"
OUTPUT_DIR = PROJECT_ROOT / "output"

for _dir in (TEMP_DIR, OUTPUT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --- Whisper (via faster-whisper) ---
# "small" balances accuracy and speed on CPU; bump to "medium" with a GPU.
WHISPER_MODEL_SIZE = "small"

# --- IndicTrans2 Translation ---
# For Indic languages, Whisper transcription is accurate but Whisper translation
# is literal/stilted. We route these to IndicTrans2 for high-quality translation.
INDICTRANS2_MODEL_NAME = "ai4bharat/indictrans2-indic-en-1B"
INDIC_LANGUAGES = {
    "hi", "mr", "bn", "ta", "te", "ur", "gu", "kn", "ml", "or", "pa", "as", "sa"
}

# --- TTS backends ---
# "edge" = edge-tts (zero setup, generic voice)
# "xtts" = Coqui XTTS-v2 (voice cloning, requires requirements-xtts.txt)
DEFAULT_VOICE_MODE = "edge"

# Dynamic pitch detection selects between these if --voice isn't explicitly passed.
DEFAULT_TTS_VOICE_FEMALE = "en-US-AriaNeural"
DEFAULT_TTS_VOICE_MALE = "en-US-GuyNeural"
PITCH_GENDER_THRESHOLD_HZ = 165.0

# Max concurrent edge-tts network requests. Keeps synthesis fast on
# long videos without overwhelming the service.
EDGE_TTS_CONCURRENCY = 10

# XTTS clones from the first N seconds of source audio.
XTTS_SPEAKER_SAMPLE_SECONDS = 8
XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# --- Time-stretching bounds ---
# Clamp stretch ratio to keep TTS sounding natural.
MAX_STRETCH_RATIO = 1.35
MIN_STRETCH_RATIO = 0.70

# Segments shorter than this (seconds) skip time-stretching entirely —
# librosa.effects.time_stretch can fail on very short audio.
MIN_SEGMENT_DURATION = 0.3

# --- ffmpeg ---
# -c:v copy: never re-encode video, only swap the audio track.
FFMPEG_AUDIO_CODEC = "aac"
FFMPEG_AUDIO_BITRATE = "192k"
