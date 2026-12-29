#!/usr/bin/env python3
"""Extract landmarks from a prerecorded video for the BEAT-style BVH exporter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


POSE_LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

HAND_LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_finger_mcp",
    "index_finger_pip",
    "index_finger_dip",
    "index_finger_tip",
    "middle_finger_mcp",
    "middle_finger_pip",
    "middle_finger_dip",
    "middle_finger_tip",
    "ring_finger_mcp",
    "ring_finger_pip",
    "ring_finger_dip",
    "ring_finger_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

POSE_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_index"),
    ("left_wrist", "left_pinky"),
    ("left_wrist", "left_thumb"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_index"),
    ("right_wrist", "right_pinky"),
    ("right_wrist", "right_thumb"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture pose and hand landmarks from a recorded pointing video."
    )
    parser.add_argument("--video", required=True, help="Input video file.")
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON file with extracted landmarks.",
    )
    parser.add_argument(
        "--preview-output",
        help="Optional annotated preview video path.",
    )
    parser.add_argument(
        "--pose-model",
        default="sprint_8_mc/generate_new_animations/models/pose_landmarker_full.task",
        help="MediaPipe Tasks pose landmarker model path.",
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        default=1,
        choices=(0, 1, 2),
        help="MediaPipe Holistic model complexity.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
    )
    return parser.parse_args()


def require_dependencies():
    try:
        import cv2  # type: ignore
        import mediapipe as mp  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install `opencv-python` and `mediapipe` first."
        ) from exc
    return cv2, mp


def has_legacy_solutions(mp) -> bool:
    return hasattr(mp, "solutions")


def serialize_landmarks(landmarks, names: list[str]) -> list[dict[str, float]] | None:
    if landmarks is None:
        return None

    serialized = []
    for index, landmark in enumerate(landmarks.landmark):
        entry = {
            "name": names[index] if index < len(names) else f"landmark_{index}",
            "x": float(landmark.x),
            "y": float(landmark.y),
            "z": float(landmark.z),
        }
        if hasattr(landmark, "visibility"):
            entry["visibility"] = float(landmark.visibility)
        if hasattr(landmark, "presence"):
            entry["presence"] = float(landmark.presence)
        serialized.append(entry)
    return serialized


def serialize_task_landmarks(landmarks, names: list[str]) -> list[dict[str, float]] | None:
    if landmarks is None:
        return None

    serialized = []
    for index, landmark in enumerate(landmarks):
        entry = {
            "name": names[index] if index < len(names) else f"landmark_{index}",
            "x": float(landmark.x),
            "y": float(landmark.y),
            "z": float(landmark.z),
        }
        if hasattr(landmark, "visibility"):
            entry["visibility"] = float(landmark.visibility)
        if hasattr(landmark, "presence"):
            entry["presence"] = float(landmark.presence)
        serialized.append(entry)
    return serialized


def main() -> None:
    args = parse_args()
    cv2, mp = require_dependencies()

    video_path = Path(args.video)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    preview_writer = None
    if args.preview_output:
        preview_path = Path(args.preview_output)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        preview_writer = cv2.VideoWriter(
            str(preview_path),
            fourcc,
            fps,
            (width, height),
        )

    use_legacy = has_legacy_solutions(mp)
    holistic = None
    pose_landmarker = None
    running_mode = None
    drawing_utils = None
    drawing_styles = None

    if use_legacy:
        drawing_utils = mp.solutions.drawing_utils
        drawing_styles = mp.solutions.drawing_styles
        holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=args.model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
    else:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = Path(args.pose_model)
        if not model_path.exists():
            raise SystemExit(
                "MediaPipe pose model is missing. Expected: "
                f"{model_path}\n"
                "Download pose_landmarker_full.task into that path, or pass "
                "`--pose-model /path/to/model.task`."
            )
        running_mode = vision.RunningMode.VIDEO
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_poses=1,
            min_pose_detection_confidence=args.min_detection_confidence,
            min_pose_presence_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
        pose_landmarker = vision.PoseLandmarker.create_from_options(options)

    frames = []
    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if use_legacy:
            result = holistic.process(rgb)
            pose_landmarks = result.pose_landmarks
            left_hand_landmarks = result.left_hand_landmarks
            right_hand_landmarks = result.right_hand_landmarks
        else:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(round((frame_index / fps) * 1000.0))
            result = pose_landmarker.detect_for_video(image, timestamp_ms)
            pose_landmarks = None
            pose_world_landmarks = None
            if result.pose_landmarks:
                pose_landmarks = type("LandmarkList", (), {})()
                pose_landmarks.landmark = result.pose_landmarks[0]
            if result.pose_world_landmarks:
                pose_world_landmarks = result.pose_world_landmarks[0]
            left_hand_landmarks = None
            right_hand_landmarks = None
        if use_legacy:
            pose_world_landmarks = None

        frame_payload = {
            "frame_index": frame_index,
            "time_sec": frame_index / fps,
            "pose_landmarks": serialize_landmarks(
                pose_landmarks,
                POSE_LANDMARK_NAMES,
            ),
            "pose_world_landmarks": serialize_task_landmarks(
                pose_world_landmarks,
                POSE_LANDMARK_NAMES,
            ),
            "left_hand_landmarks": serialize_landmarks(
                left_hand_landmarks,
                HAND_LANDMARK_NAMES,
            ),
            "right_hand_landmarks": serialize_landmarks(
                right_hand_landmarks,
                HAND_LANDMARK_NAMES,
            ),
        }
        frames.append(frame_payload)

        if preview_writer is not None and use_legacy:
            annotated = frame.copy()
            if pose_landmarks:
                drawing_utils.draw_landmarks(
                    annotated,
                    pose_landmarks,
                    mp.solutions.holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
                )
            if left_hand_landmarks:
                drawing_utils.draw_landmarks(
                    annotated,
                    left_hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=drawing_styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),
                )
            if right_hand_landmarks:
                drawing_utils.draw_landmarks(
                    annotated,
                    right_hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=drawing_styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),
                )
            preview_writer.write(annotated)
        elif preview_writer is not None:
            annotated = frame.copy()
            points = frame_payload["pose_landmarks"] or []
            by_name = {point["name"]: point for point in points}
            for start_name, end_name in POSE_CONNECTIONS:
                start = by_name.get(start_name)
                end = by_name.get(end_name)
                if not start or not end:
                    continue
                cv2.line(
                    annotated,
                    (int(start["x"] * width), int(start["y"] * height)),
                    (int(end["x"] * width), int(end["y"] * height)),
                    (40, 220, 255),
                    3,
                )
            for point in points:
                x = int(point["x"] * width)
                y = int(point["y"] * height)
                cv2.circle(annotated, (x, y), 4, (80, 255, 120), -1)
            preview_writer.write(annotated)

        frame_index += 1

    if holistic is not None:
        holistic.close()
    if pose_landmarker is not None:
        pose_landmarker.close()
    capture.release()
    if preview_writer is not None:
        preview_writer.release()

    payload = {
        "source_video": str(video_path),
        "fps": fps,
        "frame_width": width,
        "frame_height": height,
        "pose_landmark_names": POSE_LANDMARK_NAMES,
        "hand_landmark_names": HAND_LANDMARK_NAMES,
        "frames": frames,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved landmark capture: {output_path}")
    print(f"Frames processed: {len(frames)}")
    print(f"FPS detected: {fps:.3f}")


if __name__ == "__main__":
    main()
