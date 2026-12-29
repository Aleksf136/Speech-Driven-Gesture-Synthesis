#!/usr/bin/env python3
"""Compose BEAT-style datapoints from existing BVH motion and replacement speech."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-root", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--transcripts-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--id-column", default="sample_id")
    parser.add_argument("--text-column", default="new_transcript")
    parser.add_argument("--motion-glob", default="*.bvh")
    parser.add_argument("--audio-extension", default=".wav")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run(command: list[str]) -> str:
    result = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def bvh_duration(path: Path) -> float:
    frames: int | None = None
    frame_time: float | None = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("frames:"):
            frames = int(stripped.split(":", 1)[1].strip())
        elif stripped.lower().startswith("frame time:"):
            frame_time = float(stripped.split(":", 1)[1].strip())
            break
    if frames is None or frame_time is None:
        raise ValueError(f"Cannot read BVH duration: {path}")
    return frames * frame_time


def audio_duration(path: Path) -> float:
    return float(
        run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(path),
            ]
        )
    )


def atempo_filter(factor: float) -> str:
    filters: list[str] = []
    while factor < 0.5:
        filters.append("atempo=0.5")
        factor /= 0.5
    while factor > 2.0:
        filters.append("atempo=2.0")
        factor /= 2.0
    filters.append(f"atempo={factor:.8f}")
    return ",".join(filters)


def fit_audio(source: Path, output: Path, duration: float) -> float:
    source_duration = audio_duration(source)
    tempo = source_duration / duration
    fade_start = max(0.0, duration - 0.03)
    filters = ",".join(
        [
            atempo_filter(tempo),
            f"apad=whole_dur={duration:.6f}",
            f"atrim=0:{duration:.6f}",
            "asetpts=N/SR/TB",
            "afade=t=in:st=0:d=0.02",
            f"afade=t=out:st={fade_start:.6f}:d=0.03",
        ]
    )
    run(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-af", filters, str(output)])
    return source_duration


def textgrid(transcript: str, duration: float) -> str:
    escaped = transcript.replace('"', '""')
    return "\n".join(
        [
            'File type = "ooTextFile"',
            'Object class = "TextGrid"',
            "",
            "xmin = 0",
            f"xmax = {duration:.6f}",
            "tiers? <exists>",
            "size = 1",
            "item []:",
            "    item [1]:",
            '        class = "IntervalTier"',
            '        name = "transcript"',
            "        xmin = 0",
            f"        xmax = {duration:.6f}",
            "        intervals: size = 1",
            "        intervals [1]:",
            "            xmin = 0",
            f"            xmax = {duration:.6f}",
            f'            text = "{escaped}"',
            "",
        ]
    )


def resolve_motion(root: Path, sample_id: str, pattern: str) -> Path:
    sample_dir = root / sample_id
    matches = sorted(sample_dir.glob(pattern)) if sample_dir.is_dir() else sorted(root.glob(f"{sample_id}{pattern.lstrip('*')}"))
    if len(matches) != 1:
        raise ValueError(f"Expected one motion for {sample_id}, found {len(matches)}")
    return matches[0]


def main() -> int:
    args = parse_args()
    with args.transcripts_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("Transcript CSV is empty")

    report: list[dict[str, object]] = []
    for row in rows:
        sample_id = row[args.id_column].strip()
        transcript = row[args.text_column].strip()
        motion = resolve_motion(args.motion_root, sample_id, args.motion_glob)
        audio = args.audio_root / f"{sample_id}{args.audio_extension}"
        if not audio.is_file():
            raise FileNotFoundError(audio)
        target = args.output_root / sample_id
        if target.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {target}; pass --overwrite")
        duration = bvh_duration(motion)
        if args.dry_run:
            print(f"Would compose {sample_id}: {duration:.3f}s")
            continue

        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(motion, target / "clip.bvh")
        source_audio_duration = fit_audio(audio, target / "clip.wav", duration)
        (target / "transcript.txt").write_text(transcript + "\n", encoding="utf-8")
        (target / "clip.TextGrid").write_text(textgrid(transcript, duration), encoding="utf-8")
        metadata = {
            "sample_id": sample_id,
            "source_motion": str(motion),
            "source_audio": str(audio),
            "motion_duration_sec": duration,
            "source_audio_duration_sec": source_audio_duration,
            "transcript": transcript,
            "audio_fitted_to_motion_duration": True,
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        report.append(metadata)

    if not args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
        report_path = args.output_root / "composition_report.csv"
        with report_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report[0]) if report else ["sample_id"])
            writer.writeheader()
            writer.writerows(report)
        print(f"Composed {len(report)} datapoints in {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
