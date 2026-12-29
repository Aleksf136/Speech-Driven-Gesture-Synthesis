#!/usr/bin/env python3
"""Synchronize two recorded videos by the loud clap in their audio tracks."""

from __future__ import annotations

import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop two videos so a clap starts at the same time.")
    parser.add_argument("--left-video", required=True, help="Video from the left camera.")
    parser.add_argument("--right-video", required=True, help="Video from the right camera.")
    parser.add_argument("--out-dir", required=True, help="Output directory for synced clips.")
    parser.add_argument("--sample-id", default="take_001", help="Prefix for synced outputs.")
    parser.add_argument("--pre-clap-sec", type=float, default=1.0, help="Seconds to keep before the clap.")
    parser.add_argument("--post-clap-sec", type=float, default=None, help="Optional duration after clap to keep.")
    parser.add_argument("--fps", type=float, default=30.0, help="Constant output FPS.")
    parser.add_argument("--audio-rate", type=int, default=16000, help="Temporary sync audio sample rate.")
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg", help="ffmpeg executable.")
    parser.add_argument("--ffprobe", default="/usr/bin/ffprobe", help="ffprobe executable.")
    return parser.parse_args()


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def ffprobe_duration(video_path: Path, ffprobe_bin: str) -> float:
    result = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(video_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    return float(result.stdout.strip())


def extract_mono_wav(video_path: Path, wav_path: Path, sample_rate: int, ffmpeg_bin: str) -> None:
    run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-sample_fmt",
            "s16",
            str(wav_path),
        ]
    )


def read_wav_float(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wav:
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sample_rate


def moving_energy(audio: np.ndarray, sample_rate: int, window_ms: float = 20.0) -> np.ndarray:
    window = max(1, int(sample_rate * window_ms / 1000.0))
    squared = audio * audio
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(squared, kernel, mode="same")


def detect_clap_time(audio: np.ndarray, sample_rate: int) -> float:
    energy = moving_energy(audio, sample_rate)
    # Ignore the first 0.3s to avoid camera start clicks.
    start = int(0.3 * sample_rate)
    peak_index = int(np.argmax(energy[start:]) + start)
    return peak_index / sample_rate


def crop_video(
    input_path: Path,
    output_path: Path,
    start_sec: float,
    duration_sec: float,
    fps: float,
    ffmpeg_bin: str,
) -> None:
    run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_sec:.6f}",
            "-i",
            str(input_path),
            "-t",
            f"{duration_sec:.6f}",
            "-vf",
            f"fps={fps}",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_path),
        ]
    )


def main() -> None:
    args = parse_args()
    left_video = Path(args.left_video)
    right_video = Path(args.right_video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    left_wav = out_dir / f"{args.sample_id}_left_sync_audio.wav"
    right_wav = out_dir / f"{args.sample_id}_right_sync_audio.wav"
    extract_mono_wav(left_video, left_wav, args.audio_rate, args.ffmpeg)
    extract_mono_wav(right_video, right_wav, args.audio_rate, args.ffmpeg)

    left_audio, left_rate = read_wav_float(left_wav)
    right_audio, right_rate = read_wav_float(right_wav)
    left_clap = detect_clap_time(left_audio, left_rate)
    right_clap = detect_clap_time(right_audio, right_rate)

    left_duration = ffprobe_duration(left_video, args.ffprobe)
    right_duration = ffprobe_duration(right_video, args.ffprobe)

    left_start = max(0.0, left_clap - args.pre_clap_sec)
    right_start = max(0.0, right_clap - args.pre_clap_sec)
    available_after_start = min(left_duration - left_start, right_duration - right_start)
    output_duration = available_after_start
    if args.post_clap_sec is not None:
        output_duration = min(output_duration, args.pre_clap_sec + args.post_clap_sec)

    left_out = out_dir / f"{args.sample_id}_left_synced.mp4"
    right_out = out_dir / f"{args.sample_id}_right_synced.mp4"
    crop_video(left_video, left_out, left_start, output_duration, args.fps, args.ffmpeg)
    crop_video(right_video, right_out, right_start, output_duration, args.fps, args.ffmpeg)

    metadata = {
        "sample_id": args.sample_id,
        "left_video": str(left_video),
        "right_video": str(right_video),
        "left_clap_sec": left_clap,
        "right_clap_sec": right_clap,
        "left_crop_start_sec": left_start,
        "right_crop_start_sec": right_start,
        "pre_clap_sec": args.pre_clap_sec,
        "output_duration_sec": output_duration,
        "output_fps": args.fps,
        "left_synced": str(left_out),
        "right_synced": str(right_out),
    }
    metadata_path = out_dir / f"{args.sample_id}_sync_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Left clap:  {left_clap:.3f}s")
    print(f"Right clap: {right_clap:.3f}s")
    print(f"Left crop start:  {left_start:.3f}s")
    print(f"Right crop start: {right_start:.3f}s")
    print(f"Synced duration: {output_duration:.3f}s")
    print(f"Wrote: {left_out}")
    print(f"Wrote: {right_out}")
    print(f"Wrote: {metadata_path}")


if __name__ == "__main__":
    main()
