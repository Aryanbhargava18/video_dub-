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
blob (a common shortcut) loses timing information and causes drift on long
videos.

### 4. faster-whisper over openai-whisper

Same Whisper models, same accuracy, ~4x faster inference via CTranslate2 with
int8 quantization on CPU. Auto-detects GPU when available.

### 5. Concurrent I/O + Multiprocessed CPU

A 2-hour video has 500+ segments. Processing this sequentially takes ~30
minutes just for TTS. This pipeline uses `asyncio.gather` (10x concurrency)
for network I/O to download TTS audio, and Python's `ProcessPoolExecutor` to
parallelize the heavy `librosa.effects.time_stretch` calculations across all
available CPU cores. This drives synthesis time down to under 3 minutes.

### 6. Per-segment time-fitting prevents audio drift

English translations run 10-20% longer or shorter per sentence than the source.
Each segment's TTS audio is time-stretched (pitch-preserving, via librosa) to
fit its original `[start, end]` window, clamped to a natural-sounding range
(`0.70x`–`1.35x`). This prevents the compounding drift that makes unfitted
dubs go out of sync.

### 7. Per-segment error recovery

Individual TTS failures insert silence rather than crashing the pipeline.
Critical for long videos where one problematic segment shouldn't waste an
hour of processing.

## Voice Modes

| Mode | Backend | Voice Match | Setup |
|------|---------|-------------|-------|
| `edge` (default) | Microsoft edge-tts | Auto-detects Male/Female via Pitch | Zero extra setup |
| `xtts` | Coqui XTTS-v2 | Clones original speaker | `requirements-xtts.txt` |

### XTTS Setup Notes

`pip install coqui-tts` alone will likely not work as of July 2026:

1. Use `coqui-tts` (maintained fork), not the abandoned `TTS` package
2. Pin `transformers==4.57.1` — latest versions break XTTS's internal imports
3. Install `torchcodec` — undeclared dependency in recent transformers

The exact pins in `requirements-xtts.txt` resolve all three issues.

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `url` | *(required)* | YouTube video URL |
| `--whisper-model` | `small` | `tiny/base/small/medium/large-v3` |
| `--voice-mode` | `edge` | `edge` (generic) or `xtts` (voice cloning) |
| `--voice` | *auto* | edge-tts voice name (auto-selected by pitch detection) |

## Output

Each run produces:
- **Dubbed video** — `output/<title>_dubbed_<job_id>.mp4`
- **Run report** — `output/<job_id>_report.txt` (language, segments, timing stats)

Intermediate temp files are automatically cleaned up after each run.

## Known Limitations

- **Clamped stretch, not perfect sync**: If a translation is much longer than
  the source phrase, stretch is clamped rather than forced — one segment may
  drift slightly rather than sound robotic.
- **Pitch speaker sample**: Uses the first 8 seconds of audio; assumes the main
  speaker is talking in that window (holds for most single-speaker content).
- **No background music preservation**: The original audio track is fully
  replaced.

## Optional: Multi-Speaker Support

Not implemented. Architecture path if pursued: `pyannote.audio` for speaker
diarization → per-speaker XTTS voice cloning → segment-level voice selection
instead of one global voice.
