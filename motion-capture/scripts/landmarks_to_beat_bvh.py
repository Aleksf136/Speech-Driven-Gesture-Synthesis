#!/usr/bin/env python3
"""
Convert captured MediaPipe landmarks into a BEAT-style BVH.

This exporter keeps the original BEAT hierarchy and channel layout from a
template BVH, then overwrites the upper-body rotations with motion estimated
from the captured pointing video.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Joint:
    name: str
    parent: str | None
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    channel_names: list[str] = field(default_factory=list)
    channel_start: int = 0
    children: list[str] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MediaPipe landmark capture JSON into a BEAT-like BVH."
    )
    parser.add_argument("--capture-json", required=True, help="Input capture JSON.")
    parser.add_argument("--template-bvh", required=True, help="Reference BEAT BVH.")
    parser.add_argument("--output-bvh", required=True, help="Output BVH path.")
    parser.add_argument(
        "--output-fps",
        type=float,
        default=120.0,
        help="Target output frame rate. BEAT1 commonly uses 120.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=5,
        help="Moving-average window over landmark frames.",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        help="Optional output duration. When omitted, uses the last captured landmark timestamp.",
    )
    return parser.parse_args()


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.zeros(3)
    return vector / norm


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) * 0.5


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - t) * a + t * b


def moving_average(points: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(points) == 0:
        return points.copy()
    radius = window // 2
    out = np.zeros_like(points)
    for index in range(len(points)):
        lo = max(0, index - radius)
        hi = min(len(points), index + radius + 1)
        out[index] = points[lo:hi].mean(axis=0)
    return out


def rotation_matrix_from_vectors(rest: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = normalize(rest)
    b = normalize(target)
    if np.linalg.norm(a) < 1e-8 or np.linalg.norm(b) < 1e-8:
        return np.eye(3)

    v = np.cross(a, b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    s = np.linalg.norm(v)

    if s < 1e-8:
        if c > 0.0:
            return np.eye(3)
        axis = normalize(np.cross(a, np.array([1.0, 0.0, 0.0])))
        if np.linalg.norm(axis) < 1e-8:
            axis = normalize(np.cross(a, np.array([0.0, 1.0, 0.0])))
        x, y, z = axis
        return np.array(
            [
                [2 * x * x - 1, 2 * x * y, 2 * x * z],
                [2 * x * y, 2 * y * y - 1, 2 * y * z],
                [2 * x * z, 2 * y * z, 2 * z * z - 1],
            ]
        )

    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def matrix_to_euler_xyz_degrees(matrix: np.ndarray) -> np.ndarray:
    m = matrix
    if abs(m[0, 2]) < 0.999999:
        y = math.asin(m[0, 2])
        x = math.atan2(-m[1, 2], m[2, 2])
        z = math.atan2(-m[0, 1], m[0, 0])
    else:
        y = math.asin(max(-1.0, min(1.0, m[0, 2])))
        x = math.atan2(m[2, 1], m[1, 1])
        z = 0.0
    return np.degrees(np.array([x, y, z], dtype=float))


def parse_bvh(template_bvh: Path):
    text = template_bvh.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    motion_index = lines.index("MOTION")
    header_lines = lines[:motion_index]
    frame_count = int(lines[motion_index + 1].split(":", 1)[1].strip())
    frame_time = float(lines[motion_index + 2].split(":", 1)[1].strip())
    motion_lines = lines[motion_index + 3 :]
    motion_frames = [np.fromstring(line, sep=" ") for line in motion_lines if line.strip()]
    baseline_frame = motion_frames[0].copy()

    joints: dict[str, Joint] = {}
    stack: list[str] = []
    pending_joint: str | None = None
    end_site_depth = 0
    channel_cursor = 0

    for line in header_lines:
        stripped = line.strip()
        if stripped.startswith("ROOT ") or stripped.startswith("JOINT "):
            name = stripped.split()[1]
            parent = stack[-1] if stack else None
            joints[name] = Joint(name=name, parent=parent)
            if parent is not None:
                joints[parent].children.append(name)
            pending_joint = name
        elif stripped == "End Site":
            end_site_depth = 1
            pending_joint = None
        elif stripped == "{":
            if end_site_depth:
                end_site_depth += 1
            elif pending_joint is not None:
                stack.append(pending_joint)
                pending_joint = None
        elif stripped == "}":
            if end_site_depth:
                end_site_depth -= 1
            elif stack:
                stack.pop()
        elif stripped.startswith("OFFSET "):
            if not stack or end_site_depth:
                continue
            values = [float(v) for v in stripped.split()[1:4]]
            joints[stack[-1]].offset = np.array(values, dtype=float)
        elif stripped.startswith("CHANNELS "):
            if not stack:
                continue
            parts = stripped.split()
            count = int(parts[1])
            channels = parts[2 : 2 + count]
            joints[stack[-1]].channel_names = channels
            joints[stack[-1]].channel_start = channel_cursor
            channel_cursor += count

    return {
        "header_lines": header_lines,
        "frame_time": frame_time,
        "baseline_frame": baseline_frame,
        "joints": joints,
        "channel_count": channel_cursor,
    }


def rest_world_positions(joints: dict[str, Joint], root_name: str = "Hips") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}

    def walk(name: str, parent_position: np.ndarray):
        joint = joints[name]
        position = parent_position + joint.offset
        out[name] = position
        for child in joint.children:
            walk(child, position)

    out[root_name] = np.zeros(3)
    for child in joints[root_name].children:
        walk(child, out[root_name])
    return out


def unpack_landmarks(entries):
    if entries is None:
        return {}
    return {
        entry["name"]: np.array(
            [
                float(entry["x"]),
                -float(entry["y"]),
                -float(entry["z"]),
            ],
            dtype=float,
        )
        for entry in entries
    }


def unpack_world_landmarks(entries):
    if entries is None:
        return {}
    return {
        entry["name"]: np.array(
            [
                float(entry["x"]),
                -float(entry["y"]),
                -float(entry["z"]),
            ],
            dtype=float,
        )
        for entry in entries
    }


def build_pose_tracks(capture: dict, smoothing_window: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frames = capture["frames"]
    required_names = [
        "hips",
        "spine",
        "spine1",
        "spine2",
        "spine3",
        "neck",
        "neck1",
        "head",
        "left_shoulder_base",
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "left_hand_center",
        "right_shoulder_base",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
        "right_hand_center",
    ]
    raw_tracks = {name: [] for name in required_names}

    last_valid: dict[str, np.ndarray] = {}

    for frame in frames:
        pose = unpack_world_landmarks(frame.get("pose_world_landmarks"))
        if not pose:
            pose = unpack_landmarks(frame.get("pose_landmarks"))
        left_hand = unpack_landmarks(frame.get("left_hand_landmarks"))
        right_hand = unpack_landmarks(frame.get("right_hand_landmarks"))

        if not pose:
            for name in required_names:
                raw_tracks[name].append(last_valid.get(name, np.zeros(3)))
            continue

        left_hip = pose["left_hip"]
        right_hip = pose["right_hip"]
        left_shoulder = pose["left_shoulder"]
        right_shoulder = pose["right_shoulder"]
        nose = pose["nose"]
        head_center = midpoint(
            pose.get("left_ear", nose),
            pose.get("right_ear", nose),
        )
        chest = midpoint(left_shoulder, right_shoulder)
        hips = midpoint(left_hip, right_hip)

        left_shoulder_base = lerp(chest, left_shoulder, 0.35)
        right_shoulder_base = lerp(chest, right_shoulder, 0.35)

        left_hand_center = midpoint(
            left_hand.get("index_finger_mcp", pose["left_index"]),
            left_hand.get("pinky_mcp", pose["left_pinky"]),
        )
        right_hand_center = midpoint(
            right_hand.get("index_finger_mcp", pose["right_index"]),
            right_hand.get("pinky_mcp", pose["right_pinky"]),
        )

        current = {
            "hips": hips,
            "spine": lerp(hips, chest, 0.25),
            "spine1": lerp(hips, chest, 0.5),
            "spine2": lerp(hips, chest, 0.75),
            "spine3": chest,
            "neck": lerp(chest, head_center, 0.35),
            "neck1": lerp(chest, head_center, 0.7),
            "head": head_center,
            "left_shoulder_base": left_shoulder_base,
            "left_shoulder": left_shoulder,
            "left_elbow": pose["left_elbow"],
            "left_wrist": pose["left_wrist"],
            "left_hand_center": left_hand_center,
            "right_shoulder_base": right_shoulder_base,
            "right_shoulder": right_shoulder,
            "right_elbow": pose["right_elbow"],
            "right_wrist": pose["right_wrist"],
            "right_hand_center": right_hand_center,
        }

        for name in required_names:
            raw_tracks[name].append(current[name])
            last_valid[name] = current[name]

    time_values = np.array([frame["time_sec"] for frame in frames], dtype=float)
    smoothed_tracks = {
        name: moving_average(np.array(points, dtype=float), smoothing_window)
        for name, points in raw_tracks.items()
    }
    return time_values, smoothed_tracks


def resample_tracks(
    time_values: np.ndarray,
    tracks: dict[str, np.ndarray],
    output_fps: float,
    duration_sec: float | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if len(time_values) == 0:
        raise ValueError("Capture JSON contains no frames.")

    duration = duration_sec if duration_sec is not None else time_values[-1]
    frame_count = max(1, int(round(duration * output_fps)) + 1)
    output_times = np.arange(frame_count, dtype=float) / output_fps

    resampled = {}
    for name, values in tracks.items():
        interpolated = np.zeros((len(output_times), 3), dtype=float)
        for axis in range(3):
            interpolated[:, axis] = np.interp(
                output_times,
                time_values,
                values[:, axis],
            )
        resampled[name] = interpolated
    return output_times, resampled


def compute_scale(rest_positions: dict[str, np.ndarray], tracks: dict[str, np.ndarray]) -> float:
    template_width = np.linalg.norm(rest_positions["LeftArm"] - rest_positions["RightArm"])
    observed_width = np.linalg.norm(tracks["left_shoulder"][0] - tracks["right_shoulder"][0])
    if observed_width < 1e-8:
        return 1.0
    return template_width / observed_width


def apply_rotation(frame: np.ndarray, joint: Joint, euler_xyz_deg: np.ndarray):
    if not joint.channel_names:
        return
    for offset, channel in enumerate(joint.channel_names):
        if channel == "Xrotation":
            frame[joint.channel_start + offset] = euler_xyz_deg[0]
        elif channel == "Yrotation":
            frame[joint.channel_start + offset] = euler_xyz_deg[1]
        elif channel == "Zrotation":
            frame[joint.channel_start + offset] = euler_xyz_deg[2]


def set_root_translation(frame: np.ndarray, joint: Joint, translation: np.ndarray):
    if not joint.channel_names:
        return
    values = {
        "Xposition": translation[0],
        "Yposition": translation[1],
        "Zposition": translation[2],
    }
    for offset, channel in enumerate(joint.channel_names):
        if channel in values:
            frame[joint.channel_start + offset] = values[channel]


def build_frame(
    index: int,
    baseline_frame: np.ndarray,
    joints: dict[str, Joint],
    tracks: dict[str, np.ndarray],
    scale: float,
    root_translation_base: np.ndarray,
) -> np.ndarray:
    frame = baseline_frame.copy()

    observed = {
        "Hips": tracks["hips"][index],
        "Spine": tracks["spine"][index],
        "Spine1": tracks["spine1"][index],
        "Spine2": tracks["spine2"][index],
        "Spine3": tracks["spine3"][index],
        "Neck": tracks["neck"][index],
        "Neck1": tracks["neck1"][index],
        "Head": tracks["head"][index],
        "LeftShoulder": tracks["left_shoulder_base"][index],
        "LeftArm": tracks["left_shoulder"][index],
        "LeftForeArm": tracks["left_elbow"][index],
        "LeftHand": tracks["left_wrist"][index],
        "RightShoulder": tracks["right_shoulder_base"][index],
        "RightArm": tracks["right_shoulder"][index],
        "RightForeArm": tracks["right_elbow"][index],
        "RightHand": tracks["right_wrist"][index],
    }

    virtual_children = {
        "Hips": "Spine",
        "Spine": "Spine1",
        "Spine1": "Spine2",
        "Spine2": "Spine3",
        "Spine3": "Neck",
        "Neck": "Neck1",
        "Neck1": "Head",
        "LeftShoulder": "LeftArm",
        "LeftArm": "LeftForeArm",
        "LeftForeArm": "LeftHand",
        "RightShoulder": "RightArm",
        "RightArm": "RightForeArm",
        "RightForeArm": "RightHand",
    }

    global_rotations = {"Hips": np.eye(3)}

    hip_delta = (tracks["hips"][index] - tracks["hips"][0]) * scale
    root_translation = root_translation_base + hip_delta
    set_root_translation(frame, joints["Hips"], root_translation)

    rotation_order = [
        "Hips",
        "Spine",
        "Spine1",
        "Spine2",
        "Spine3",
        "Neck",
        "Neck1",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "RightShoulder",
        "RightArm",
        "RightForeArm",
    ]

    for joint_name in rotation_order:
        child_name = virtual_children[joint_name]
        joint = joints[joint_name]
        parent_rotation = (
            global_rotations[joint.parent]
            if joint.parent is not None and joint.parent in global_rotations
            else np.eye(3)
        )

        rest_direction = joints[child_name].offset
        target_direction_global = observed[child_name] - observed[joint_name]
        target_direction_local = parent_rotation.T @ target_direction_global
        local_rotation = rotation_matrix_from_vectors(rest_direction, target_direction_local)
        global_rotations[joint_name] = parent_rotation @ local_rotation

        euler = matrix_to_euler_xyz_degrees(local_rotation)
        apply_rotation(frame, joint, euler)

    return frame


def format_frame(frame: np.ndarray) -> str:
    return " ".join(f"{value:.6f}" for value in frame.tolist())


def main() -> None:
    args = parse_args()

    capture_path = Path(args.capture_json)
    template_path = Path(args.template_bvh)
    output_path = Path(args.output_bvh)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    bvh = parse_bvh(template_path)
    time_values, tracks = build_pose_tracks(capture, args.smoothing_window)
    _, resampled_tracks = resample_tracks(
        time_values,
        tracks,
        args.output_fps,
        duration_sec=args.duration_sec,
    )

    joints = bvh["joints"]
    rest_positions = rest_world_positions(joints)
    scale = compute_scale(rest_positions, resampled_tracks)
    baseline_frame = bvh["baseline_frame"]
    hips_joint = joints["Hips"]
    root_base = np.zeros(3)
    for offset, channel in enumerate(hips_joint.channel_names):
        if channel == "Xposition":
            root_base[0] = baseline_frame[hips_joint.channel_start + offset]
        elif channel == "Yposition":
            root_base[1] = baseline_frame[hips_joint.channel_start + offset]
        elif channel == "Zposition":
            root_base[2] = baseline_frame[hips_joint.channel_start + offset]

    frames = [
        build_frame(
            index=i,
            baseline_frame=baseline_frame,
            joints=joints,
            tracks=resampled_tracks,
            scale=scale,
            root_translation_base=root_base,
        )
        for i in range(len(next(iter(resampled_tracks.values()))))
    ]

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

    print(f"Saved BVH: {output_path}")
    print(f"Frames: {len(frames)}")
    print(f"Output FPS: {args.output_fps:.3f}")
    print(f"Template copied from: {template_path}")


if __name__ == "__main__":
    main()
