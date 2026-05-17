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
