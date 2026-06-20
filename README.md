# Automated Video Dubbing System

Takes a YouTube URL in any language and produces an English-dubbed version —
same video, matched timing, natural voice.

```bash
python main.py "https://youtube.com/watch?v=xxxxx"
python main.py "https://youtube.com/watch?v=xxxxx" --whisper-model medium
python main.py "https://youtube.com/watch?v=xxxxx" --voice-mode xtts
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Requires `ffmpeg` on PATH (`brew install ffmpeg` / `apt install ffmpeg`).

**For voice cloning** (`--voice-mode xtts`):

```bash
pip install -r requirements-xtts.txt
```

## Architecture

```
YouTube URL
    │
    ▼
[fetch.py]        yt-dlp download → ffmpeg 16kHz mono WAV extraction
    │
    ▼
[pitch.py]        Extract speaker sample → librosa F0 estimation → auto-select
    │              male/female TTS voice to reasonably match original speaker.
    ▼
[transcribe.py]   Language detection pass.
