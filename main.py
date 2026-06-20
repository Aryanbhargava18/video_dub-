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
