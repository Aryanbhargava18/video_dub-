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
    │              ├─ Non-Indic: faster-whisper task="translate" (fast)
    │              └─ Indic (Hindi, etc): transcribe → IndicTrans2 (accurate)
    ▼
[synthesize.py]   Per-segment TTS → time-fitted to original duration
    │              edge-tts (default, 10x concurrent) or XTTS-v2 (cloning).
    │              Time-stretching is parallelized across all CPU cores.
    ▼
[remix.py]        Segments placed at original timestamps on silent timeline
    │              → muxed into video (-c:v copy, no video re-encoding)
    ▼
output/*.mp4 + run report
```

## Key Design Decisions

### 1. Two-Stage Translation for Indic Languages

Whisper's multilingual training is excellent for European languages, but its
English translations for Indic languages (like Hindi or Tamil) are notoriously
literal and stilted.

If the source is an Indic language, the pipeline dynamically routes the native
transcription through **IndicTrans2** (`ai4bharat/indictrans2-indic-en-1B`),
as suggested in the assignment constraints, ensuring maximum translation quality.
European languages stay on Whisper's fast `task="translate"` path.

### 2. Auto-Pitch Voice Selection (Reasonable Match)

Instead of hardcoding a single default TTS voice, the pipeline uses `librosa.yin`
on a sample of the source audio to estimate the speaker's median fundamental
frequency (pitch). It automatically switches between `en-US-GuyNeural` (Male)
and `en-US-AriaNeural` (Female). This guarantees the dubbed voice reasonably
matches the speaker without the overhead of full XTTS cloning.

### 3. Segments survive the entire pipeline

Whisper returns timestamped segments — `(start, end, text)`. These timestamps
are carried unchanged through synthesis and remix. This is what keeps dubbed
speech aligned to the speaker's lips. Flattening segments into a single text
