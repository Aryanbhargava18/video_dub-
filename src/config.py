"""Central configuration — every tunable in one place."""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMP_DIR = PROJECT_ROOT / "temp"
OUTPUT_DIR = PROJECT_ROOT / "output"

for _dir in (TEMP_DIR, OUTPUT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --- Whisper (via faster-whisper) ---
