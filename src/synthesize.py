"""
Stage 3 — Synthesize English TTS, time-fitted to original segment durations.

Two backends behind one interface:
  "edge" (default) — edge-tts, concurrent network calls with retry
  "xtts"           — Coqui XTTS-v2 voice cloning

Per-segment time-fitting is shared by both backends. English translations
run 10-20% longer/shorter per sentence than the source — unfitted, these
mismatches compound into visible desync on long videos.
"""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import edge_tts
import librosa
import numpy as np
import soundfile as sf

from . import config
from .transcribe import Segment


@dataclass
class SynthesizedSegment:
    start: float
    end: float
    audio_path: Path
    stretch_ratio: float   # 1.0 = no stretching applied


def synthesize_segments(
    segments: list[Segment],
    job_id: str,
    voice_mode: str = config.DEFAULT_VOICE_MODE,
    source_audio_path: Path | None = None,
    voice: str = config.DEFAULT_TTS_VOICE_FEMALE,
) -> list[SynthesizedSegment]:
    """Generate time-fitted English TTS audio for each segment."""
    if not segments:
        return []

    seg_dir = config.TEMP_DIR / f"{job_id}_segments"
    seg_dir.mkdir(exist_ok=True)

    if voice_mode == "edge":
        raw_paths = _synthesize_all_edge(segments, seg_dir, voice)
    elif voice_mode == "xtts":
        if source_audio_path is None:
            raise ValueError(
                "voice_mode='xtts' requires source_audio_path for speaker cloning."
            )
        raw_paths = _synthesize_all_xtts(segments, seg_dir, source_audio_path, job_id)
    else:
        raise ValueError(f"Unknown voice_mode: '{voice_mode}'")

    # Time-fit all segments (CPU-bound, parallelized across all cores).
    results = []
    total = len(segments)
    stretched_count = 0

    print("[synthesize] Time-fitting segments (multiprocessing)...")
    
    # ProcessPoolExecutor scales librosa's heavy CPU operations across all cores.
    with ProcessPoolExecutor() as executor:
        futures = []
        for i, seg in enumerate(segments):
            target_duration = seg.end - seg.start
            raw_path = raw_paths[i]
            fitted_path = seg_dir / f"seg_{i:05d}_fitted.wav"
            
            if raw_path is None:
                # Synthesis failed for this segment — insert silence directly.
                _write_silence(fitted_path, target_duration)
                futures.append((seg, fitted_path, 1.0))
            else:
                f = executor.submit(
                    _fit_to_duration, raw_path, fitted_path, target_duration
                )
                futures.append((seg, fitted_path, f))

        for seg, fitted_path, f in futures:
            if isinstance(f, float):
                stretch_ratio = f
            else:
                try:
                    stretch_ratio = f.result()
                except Exception as e:
                    print(f"\n[synthesize] WARNING: Time-stretch failed for segment ({e})")
                    target_duration = seg.end - seg.start
                    _write_silence(fitted_path, target_duration)
                    stretch_ratio = 1.0

            if abs(stretch_ratio - 1.0) >= 0.02:
                stretched_count += 1

            results.append(SynthesizedSegment(
                start=seg.start, end=seg.end,
                audio_path=fitted_path, stretch_ratio=stretch_ratio,
            ))

    failed = sum(1 for p in raw_paths if p is None)
    print(f"[synthesize] Time-fitted {total} segments "
          f"({stretched_count} stretched, {failed} failed)")
    return results


# --- Backend: edge-tts (concurrent with retry) ---

_MAX_RETRIES = 3


def _synthesize_all_edge(
    segments: list[Segment], seg_dir: Path, voice: str
) -> list[Path | None]:
    """Download all TTS as MP3 concurrently, then convert to WAV.

    Two-phase approach: async downloads don't block on CPU-bound
    librosa conversions, and vice versa."""

    async def _download_all() -> list[Path | None]:
        sem = asyncio.Semaphore(config.EDGE_TTS_CONCURRENCY)
        completed = 0
        total = len(segments)

        async def _download_one(i: int, seg: Segment) -> Path | None:
            nonlocal completed
            mp3_path = seg_dir / f"seg_{i:05d}_raw.mp3"
            try:
                async with sem:
                    # Retry on transient network failures — at 500+ segments,
                    # even a 1% failure rate means 5 silent gaps without this.
                    for attempt in range(_MAX_RETRIES):
                        try:
                            comm = edge_tts.Communicate(seg.text, voice)
                            await comm.save(str(mp3_path))
                            break
                        except Exception:
                            if attempt == _MAX_RETRIES - 1:
                                raise
                            await asyncio.sleep(0.5 * (attempt + 1))
                return mp3_path
            except Exception as e:
                print(f"\n[synthesize] WARNING: Segment {i} failed "
                      f"after {_MAX_RETRIES} attempts ({e})")
                mp3_path.unlink(missing_ok=True)
                return None
            finally:
                completed += 1
                if completed % 10 == 0 or completed == total:
                    pct = completed / total * 100
                    print(f"\r[synthesize] {completed}/{total} ({pct:.0f}%) "
                          f"[edge, {config.EDGE_TTS_CONCURRENCY}x concurrent]",
                          end="", flush=True)

        tasks = [_download_one(i, seg) for i, seg in enumerate(segments)]
        results = await asyncio.gather(*tasks)
        print()
        return results

    # Phase 1: download all MP3s concurrently (I/O-bound).
    mp3_paths = asyncio.run(_download_all())

    # Phase 2: convert MP3 → WAV sequentially (fast per file, avoids ProcessPool overhead).
    wav_paths: list[Path | None] = []
    for i, mp3_path in enumerate(mp3_paths):
        if mp3_path is None:
            wav_paths.append(None)
            continue
        wav_path = seg_dir / f"seg_{i:05d}_raw.wav"
        try:
            audio, sr = librosa.load(str(mp3_path), sr=None)
            sf.write(str(wav_path), audio, sr)
            mp3_path.unlink(missing_ok=True)
            wav_paths.append(wav_path)
        except Exception as e:
            print(f"\n[synthesize] WARNING: MP3 conversion failed for segment {i} ({e})")
            mp3_path.unlink(missing_ok=True)
            wav_paths.append(None)

    return wav_paths


# --- Backend: XTTS voice cloning (sequential, GPU-bound) ---

_xtts_model_cache = {}


def _synthesize_all_xtts(
    segments: list[Segment], seg_dir: Path,
    source_audio_path: Path, job_id: str
) -> list[Path | None]:
    """Synthesize all segments with XTTS voice cloning."""
    try:
        from TTS.api import TTS
    except ImportError as e:
        raise ImportError(
            "voice_mode='xtts' requires coqui-tts. Install with:\n"
            "  pip install -r requirements-xtts.txt"
        ) from e

    speaker_sample_path = _extract_speaker_sample(source_audio_path, job_id)

    if "model" not in _xtts_model_cache:
        print("[synthesize] Loading XTTS-v2 model (~2GB, one-time download)...")
        _xtts_model_cache["model"] = TTS(config.XTTS_MODEL_NAME)

    model = _xtts_model_cache["model"]
