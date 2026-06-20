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
