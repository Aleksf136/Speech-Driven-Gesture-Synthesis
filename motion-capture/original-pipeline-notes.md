# Custom Pointing Sample Pipeline

This folder now contains a minimal two-step pipeline for creating one custom
training sample in a BEAT-like BVH format.

## What it does

1. `visual_capture_script.py`
   Processes a prerecorded video with MediaPipe Holistic and saves pose + hand
   landmarks to JSON.

2. `landmarks_to_beat_bvh.py`
   Reads that JSON, copies a real BEAT hierarchy from a template BVH, and
   writes a new BVH where the upper body follows the captured pointing motion.

The exporter currently focuses on:

- torso
- neck/head
- shoulders
- elbows
- wrists

The lower body and detailed finger joints stay close to the template pose so we
can get one training-compatible sample through the pipeline quickly.

## Install

```bash
conda run -n py4e python -m pip install opencv-python mediapipe numpy
mkdir -p sprint_8_mc/generate_new_animations/models
wget -O sprint_8_mc/generate_new_animations/models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
```

## Step 1: extract landmarks from your video

```bash
conda run -n py4e python sprint_8_mc/generate_new_animations/visual_capture_script.py \
  --video /path/to/pointing_take.mp4 \
  --output /tmp/pointing_take_landmarks.json \
  --preview-output /tmp/pointing_take_preview.mp4
```

## Step 2: convert landmarks to BEAT-style BVH

Use a real BEAT sample as the template skeleton:

```bash
conda run -n py4e python sprint_8_mc/generate_new_animations/landmarks_to_beat_bvh.py \
  --capture-json /tmp/pointing_take_landmarks.json \
  --template-bvh parsing_beat1_samples/beat1_selected/beat_english_v0.2.1/beat_english_v0.2.1/13/13_lu_0_87_87.bvh \
  --output-bvh /tmp/custom_pointing_sample.bvh \
  --duration-sec 14.144
```

## Notes

- BEAT1 samples usually use `120 FPS`, and the exporter writes `120 FPS` by default.
- The output hierarchy and channel count match the chosen template BVH.
- This is a first-pass conversion. It should be treated as a bootstrap tool for
  creating and inspecting custom samples, not as a finished mocap pipeline yet.
- The next likely improvement is calibration against Blender or a BVH viewer so
  we can correct axis signs and shoulder/arm rotations if needed.
