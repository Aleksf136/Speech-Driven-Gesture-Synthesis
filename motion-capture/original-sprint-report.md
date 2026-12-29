# Motion Capture Report

In this sprint we tested whether we can create our own gesture samples instead of only manually editing existing BEAT BVH files.

The main goal was to capture real upper-body gestures from video, extract body landmarks, and convert the result into a BEAT-compatible animation format. This is useful because pointing gestures depend on timing, body direction, and the spoken context. A recorded gesture gives us a more realistic starting point than manually rotating an arm inside an existing BVH file.

We created a small motion-capture pipeline inside `generate_new_animations`. The pipeline uses MediaPipe to detect pose landmarks from recorded phone videos, saves the tracked body points as JSON, and then converts those landmarks into BVH motion using a real BEAT sample as the template skeleton.

The images below are from the second recording location. The yellow lines and green points show what was captured: body pose, arm bones, hand points, and basic face landmarks.

![Captured raised-arm pose](generate_new_animations/synced/take_002_claps_long/report_frames/capture_raised_arms.jpg)

![Captured pointing gesture](generate_new_animations/synced/take_002_claps_long/report_frames/capture_pointing.jpg)

![Captured hand gesture](generate_new_animations/synced/take_002_claps_long/report_frames/capture_hand_gesture.jpg)

The first version focuses mainly on upper-body motion:

- torso
- neck and head
- shoulders
- elbows
- wrists

This was enough to generate experimental pointing and gesture samples while keeping the output compatible with the BEAT-style hierarchy. The lower body and detailed finger joints are still mostly copied from the template BVH, because the priority was to build a working end-to-end prototype first.

We also tested a two-camera workflow. Two recorded videos were synchronized, pose landmarks were extracted from both views, and the two tracks were fused into one BVH output. This was added because a single camera can lose depth information or produce unstable arm positions when the body turns.

The main files produced in this sprint are:

- `visual_capture_script.py`: extracts pose and hand landmarks from video
- `landmarks_to_beat_bvh.py`: converts one landmark capture into BEAT-style BVH
- `sync_two_videos.py`: synchronizes two camera recordings using audio
- `two_view_to_beat_bvh.py`: fuses two synchronized captures into one BVH
- `custom_samples/`: contains generated custom BEAT-like samples with BVH, audio, TextGrid, and metadata
- `synced/`: contains synchronized videos, landmark captures, previews, and fused outputs

The result is not a finished production-quality motion-capture system yet, but it proves that custom gesture data can be generated from our own recordings. This gives us a better path for creating target-aware pointing samples than manually changing existing BEAT animations.

Conclusion: the motion-capture experiment was successful as a prototype. The next step should be visual calibration in Blender or another BVH viewer, so we can correct arm axes, shoulder rotations, and body orientation before using the generated samples for training.
