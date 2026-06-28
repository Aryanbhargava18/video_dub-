#!/usr/bin/env python3
"""
Automated Video Dubbing System
================================
Dubs a YouTube video into English: same video, matched timing, natural voice.

Usage:
    python main.py <youtube_url>
    python main.py <youtube_url> --whisper-model medium
    python main.py <youtube_url> --voice-mode xtts

Pipeline: fetch → transcribe+translate → synthesize → remix
"""

import argparse
import shutil
import sys
import time
import uuid
from pathlib import Path

from src import config, fetch, pitch, remix, synthesize, transcribe


def run_pipeline(url: str, whisper_model: str, voice_mode: str, voice: str | None) -> Path:
    job_id = uuid.uuid4().hex[:8]
    t_start = time.time()

    print(f"\n{'=' * 60}")
    print(f"Job {job_id}: {url}")
    print(f"Whisper: {whisper_model} | Voice Mode: {voice_mode}")
    print(f"{'=' * 60}\n")

    # Stage 1: Fetch
    t0 = time.time()
    fetched = fetch.download_video(url, job_id)
    print(f"[timing] fetch: {time.time() - t0:.1f}s\n")
    
    # Optional dynamic voice selection (if not explicitly overridden and using edge)
    if voice_mode == "edge" and voice is None:
        gender = pitch.extract_sample_and_detect_gender(fetched.audio_path, job_id)
        if gender == "male":
            voice = config.DEFAULT_TTS_VOICE_MALE
        else:
            voice = config.DEFAULT_TTS_VOICE_FEMALE
    elif voice is None:
        # Fallback if somehow None and not edge (xtts doesn't use this anyway)
        voice = config.DEFAULT_TTS_VOICE_FEMALE

    # Stage 2: Transcribe + Translate (Routing Indic vs Non-Indic internally)
    t0 = time.time()
    transcript = transcribe.transcribe_and_translate(
        fetched.audio_path, model_size=whisper_model
    )
    if not transcript.segments:
        print("[warning] No speech detected — output will have silent audio.")
    print(f"[timing] transcribe+translate: {time.time() - t0:.1f}s\n")

    # Stage 3: Synthesize
    t0 = time.time()
    synthesized = synthesize.synthesize_segments(
        transcript.segments,
        job_id,
        voice_mode=voice_mode,
        source_audio_path=fetched.audio_path,
        voice=voice,
    )
    print(f"[timing] synthesize: {time.time() - t0:.1f}s\n")

    # Stage 4: Remix
    t0 = time.time()
    dubbed_track = remix.build_dubbed_audio_track(
        synthesized, fetched.duration_seconds, job_id
    )
    safe_title = "".join(c if c.isalnum() or c in " -_" else "" for c in fetched.title)[:60]
    output_path = config.OUTPUT_DIR / f"{safe_title}_dubbed_{job_id}.mp4"
    remix.swap_audio_into_video(fetched.video_path, dubbed_track, output_path)
    print(f"[timing] remix: {time.time() - t0:.1f}s\n")

    total_time = time.time() - t_start

    # Write run report and clean up
    _write_run_report(
        job_id, url, fetched, transcript, synthesized,
        voice_mode, total_time, output_path, voice
    )
    _cleanup_temp(job_id)

    print(f"{'=' * 60}")
    print(f"Done in {total_time / 60:.1f} min")
    print(f"Output: {output_path}")
    print(f"{'=' * 60}")

    return output_path


def _write_run_report(
    job_id, url, fetched, transcript, synthesized,
    voice_mode, total_time, output_path, voice
):
    """Write a human-readable run report alongside the output."""
    stretched = sum(1 for s in synthesized if abs(s.stretch_ratio - 1.0) >= 0.02)
    report_path = config.OUTPUT_DIR / f"{job_id}_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Job ID:           {job_id}\n")
        f.write(f"Source URL:       {url}\n")
        f.write(f"Title:            {fetched.title}\n")
        f.write(f"Duration:         {fetched.duration_seconds / 60:.1f} min\n")
        f.write(f"Source language:   {transcript.detected_source_language}\n")
        f.write(f"Voice mode:       {voice_mode} ({voice})\n")
        f.write(f"Segments:         {len(transcript.segments)}\n")
        f.write(f"Time-stretched:   {stretched}/{len(synthesized)}\n")
        f.write(f"Processing time:  {total_time / 60:.1f} min\n")
        f.write(f"Output:           {output_path}\n")
    print(f"[report] {report_path.name}")


def _cleanup_temp(job_id: str):
    """Remove intermediate files for this job to reclaim disk space."""
    removed = 0
    for path in config.TEMP_DIR.iterdir():
        if path.name.startswith(job_id):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed += 1
    if removed:
        print(f"[cleanup] Removed {removed} temp files for job {job_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Dub a YouTube video into English."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "--whisper-model",
        default=config.WHISPER_MODEL_SIZE,
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help=f"Whisper model size (default: {config.WHISPER_MODEL_SIZE})",
    )
    parser.add_argument(
        "--voice-mode",
        default=config.DEFAULT_VOICE_MODE,
        choices=["edge", "xtts"],
        help=f"TTS backend (default: {config.DEFAULT_VOICE_MODE})",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="edge-tts voice name (default: auto-selected by pitch detection)",
    )
    args = parser.parse_args()

    try:
        run_pipeline(args.url, args.whisper_model, args.voice_mode, args.voice)
    except KeyboardInterrupt:
        print("\n[interrupted] Pipeline cancelled by user.")
        sys.exit(130)
    except Exception as e:
        print(f"\n[error] Pipeline failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
