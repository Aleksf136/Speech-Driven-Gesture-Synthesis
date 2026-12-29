#!/usr/bin/env python3
"""
Fuse two synchronized MediaPipe captures and export a BEAT-style BVH.

The two cameras do not share the same coordinate system. This script uses the
early T-pose section to estimate a similarity transform from the right camera's
landmark space into the left camera's landmark space, then averages both tracks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from landmarks_to_beat_bvh import (
    build_frame,
    build_pose_tracks,
    compute_scale,
    format_frame,
    parse_bvh,
    resample_tracks,
    rest_world_positions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse two synced landmark captures into a BEAT-like BVH."
    )
    parser.add_argument("--left-capture-json", required=True, help="Left/PXL capture JSON.")
    parser.add_argument("--right-capture-json", required=True, help="Right/WIN capture JSON.")
    parser.add_argument("--template-bvh", required=True, help="Reference BEAT BVH.")
    parser.add_argument("--output-bvh", required=True, help="Output fused BVH path.")
    parser.add_argument("--output-fps", type=float, default=120.0)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument(
        "--align-start-sec",
        type=float,
        default=3.0,
        help="Start of T-pose/alignment window in synced video time.",
    )
    parser.add_argument(
        "--align-end-sec",
        type=float,
        default=6.0,
        help="End of T-pose/alignment window in synced video time.",
    )
    parser.add_argument(
        "--left-weight",
        type=float,
        default=0.5,
        help="Blend weight for the left camera after alignment.",
    )
    parser.add_argument(
        "--right-weight",
        type=float,
        default=0.5,
        help="Blend weight for the right camera after alignment.",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        help="Optional output duration. Defaults to the shorter capture duration.",
    )
    return parser.parse_args()


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return scale, rotation, translation mapping src points onto dst points."""
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("Expected matching Nx3 point arrays for alignment.")
    if len(src) < 3:
        raise ValueError("Need at least three point pairs for alignment.")

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    covariance = (src_centered.T @ dst_centered) / len(src)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0.0:
        correction[-1, -1] = -1.0

    rotation = u @ correction @ vt
    src_variance = np.mean(np.sum(src_centered * src_centered, axis=1))
    if src_variance < 1e-8:
        scale = 1.0
    else:
        scale = float(np.sum(singular_values * np.diag(correction)) / src_variance)
    translation = dst_mean - scale * (src_mean @ rotation)
    return scale, rotation, translation


def transform_tracks(
    tracks: dict[str, np.ndarray],
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        name: scale * (values @ rotation) + translation
        for name, values in tracks.items()
    }


def collect_alignment_points(
    times: np.ndarray,
    left_tracks: dict[str, np.ndarray],
    right_tracks: dict[str, np.ndarray],
    start_sec: float,
    end_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    names = [
        "hips",
        "spine3",
        "neck",
        "head",
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
    ]
    mask = (times >= start_sec) & (times <= end_sec)
    if not np.any(mask):
        raise ValueError(
            f"No alignment frames found in {start_sec:.2f}-{end_sec:.2f}s."
        )

    left_points = []
    right_points = []
    for name in names:
        left_points.append(left_tracks[name][mask])
        right_points.append(right_tracks[name][mask])
    return np.concatenate(right_points, axis=0), np.concatenate(left_points, axis=0)


def fuse_tracks(
    left_tracks: dict[str, np.ndarray],
    right_tracks: dict[str, np.ndarray],
    left_weight: float,
    right_weight: float,
) -> dict[str, np.ndarray]:
    total = left_weight + right_weight
    if total <= 0.0:
        raise ValueError("At least one camera weight must be positive.")
    return {
        name: (left_tracks[name] * left_weight + right_tracks[name] * right_weight) / total
        for name in left_tracks
    }


def root_translation_base(baseline_frame: np.ndarray, hips_joint) -> np.ndarray:
    root_base = np.zeros(3)
    for offset, channel in enumerate(hips_joint.channel_names):
        if channel == "Xposition":
            root_base[0] = baseline_frame[hips_joint.channel_start + offset]
        elif channel == "Yposition":
            root_base[1] = baseline_frame[hips_joint.channel_start + offset]
        elif channel == "Zposition":
            root_base[2] = baseline_frame[hips_joint.channel_start + offset]
    return root_base


def main() -> None:
    args = parse_args()

    left_capture = json.loads(Path(args.left_capture_json).read_text(encoding="utf-8"))
    right_capture = json.loads(Path(args.right_capture_json).read_text(encoding="utf-8"))

    left_times, left_tracks = build_pose_tracks(left_capture, args.smoothing_window)
    right_times, right_tracks = build_pose_tracks(right_capture, args.smoothing_window)

    duration = args.duration_sec
    if duration is None:
        duration = min(float(left_times[-1]), float(right_times[-1]))

    output_times, left_resampled = resample_tracks(
        left_times,
        left_tracks,
        args.output_fps,
        duration_sec=duration,
    )
    _, right_resampled = resample_tracks(
        right_times,
        right_tracks,
        args.output_fps,
        duration_sec=duration,
    )

    right_points, left_points = collect_alignment_points(
        output_times,
        left_resampled,
        right_resampled,
        args.align_start_sec,
        args.align_end_sec,
    )
    align_scale, align_rotation, align_translation = estimate_similarity_transform(
        right_points,
        left_points,
    )
    right_aligned = transform_tracks(
        right_resampled,
        align_scale,
        align_rotation,
        align_translation,
    )
    fused_tracks = fuse_tracks(
        left_resampled,
        right_aligned,
        args.left_weight,
        args.right_weight,
    )

    bvh = parse_bvh(Path(args.template_bvh))
    joints = bvh["joints"]
    rest_positions = rest_world_positions(joints)
    bvh_scale = compute_scale(rest_positions, fused_tracks)
    baseline_frame = bvh["baseline_frame"]
    root_base = root_translation_base(baseline_frame, joints["Hips"])

    frames = [
        build_frame(
            index=index,
            baseline_frame=baseline_frame,
            joints=joints,
            tracks=fused_tracks,
            scale=bvh_scale,
            root_translation_base=root_base,
        )
        for index in range(len(output_times))
    ]

    output_path = Path(args.output_bvh)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join(bvh["header_lines"])
    motion = "\n".join(
        [
            "MOTION",
            f"Frames: {len(frames)}",
            f"Frame Time: {1.0 / args.output_fps:.6f}",
            *[format_frame(frame) for frame in frames],
        ]
    )
    output_path.write_text(f"{header}\n{motion}\n", encoding="utf-8")

    print(f"Saved fused BVH: {output_path}")
    print(f"Frames: {len(frames)}")
    print(f"Output FPS: {args.output_fps:.3f}")
    print(f"Duration: {duration:.3f}s")
    print(f"Right-to-left alignment scale: {align_scale:.6f}")


if __name__ == "__main__":
    main()
