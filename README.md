# Speech-Driven Gesture Synthesis for Transit Assistants

**Oleksandr Kirtoaka · Technische Hochschule Ingolstadt · Summer semester 2026**

When a virtual station assistant says “The platform is on your left,” its arm should point in the right direction at the right moment. Our team worked on generating these gestures from speech. I worked on the data that connected the spoken instructions to the motion.

I assembled **1,000 training examples for 22 station locations** using motion clips curated by a teammate. Each location had 45 or 46 examples. The source clips covered five pointing directions, so I limited the dataset to locations we could represent with those gestures.

## System architecture

![System pipeline](assets/system-pipeline.png)

System architecture diagram designed by me during the team project.

## Getting the timing right

Matching the length of an audio clip to an animation still left a problem. The avatar could finish pointing before the listener heard “left.” I used gesture-peak timestamps supplied by a teammate to place the direction word closer to the point of maximum arm extension. I also reviewed rendered samples to catch ambiguous gestures and timing errors.

When online speech generation hit usage limits, I prepared a queue of transcripts and sample IDs for local text-to-speech generation. A teammate ran the model, and I matched the resulting WAV files back to their motion clips and generated the TextGrid annotations.

### Dataset preparation workflow

![Dataset preparation workflow](assets/dataset-workflow.png)

Workflow designed by me for preparing synchronized motion, audio and transcript data.

## Code in this repository

Two standalone Python workflows from my part of the project are included here.

- **[Dataset generation](dataset-generation/README.md)** combines existing BVH motion, recorded or synthesized WAV audio and a transcript. It adjusts audio duration with FFmpeg and writes a TextGrid, metadata and a CSV report. The script expects prepared speech and creates one interval for the full transcript. Peak detection, speech synthesis and word-level alignment are separate steps.
- **[Motion capture](motion-capture/README.md)** uses MediaPipe and OpenCV to extract upper-body motion from one or two camera views and export it to a BEAT-style BVH skeleton. I tested this as an alternative source of gestures. The results were too inconsistent for training, so we used curated BEAT1 clips for the final dataset.

## Try it with synthetic data

From the repository root, run these commands with **Python 3.10+**. The example creates a one-second BVH animation and a silent WAV in a new local folder. The dry run checks file matching and reads the animation duration. It requires no model, original recordings or FFmpeg.

```sh
python dataset-generation/examples/create_sample.py
python dataset-generation/scripts/compose_triplets.py --motion-root inputs/demo/motions --audio-root inputs/demo/new_audio --transcripts-csv inputs/demo/transcripts.csv --output-root outputs/demo --dry-run
```

Expected output from the second command is `Would compose demo_001: 1.000s`. For audio processing, install FFmpeg and ffprobe and see the [dataset guide](dataset-generation/README.md).

## Scope and license

The full team project included model training and avatar visualization. This repository contains the two workflows and their documentation. The training dataset, source recordings and model weights are excluded.

[License](LICENSE)