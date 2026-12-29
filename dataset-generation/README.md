# Final Datapoints from Old Animation, New Audio, and New Transcript

This workflow keeps an existing BVH animation and replaces its speech side.
For every sample it:

1. copies the old animation to `clip.bvh`;
2. fits the new audio duration to the animation and writes `clip.wav`;
3. writes the new transcript to `transcript.txt`;
4. creates a matching `clip.TextGrid` transcript tier;
5. records source paths and durations in `metadata.json`.

The source animation and audio are never changed.

## Requirements

- Python 3.10 or newer
- FFmpeg and `ffprobe` available on `PATH`

Check FFmpeg:

```bash
ffmpeg -version
ffprobe -version
```

## Input layout

Motion can be stored in one folder per sample:

```text
motions/
  sample_001/
    old_animation.bvh
  sample_002/
    old_animation.bvh
```

New audio filenames must match the sample IDs:

```text
new_audio/
  sample_001.wav
  sample_002.wav
```

Create `transcripts.csv`:

```csv
sample_id,new_transcript
sample_001,Platform one is on your left.
sample_002,The ticket counter is behind you on the right.
```

Flat motion files named `sample_001.bvh`, `sample_002.bvh`, and so on are also
accepted.

## Run safely first

From this workflow directory:

```bash
python scripts/compose_triplets.py \
  --motion-root motions \
  --audio-root new_audio \
  --transcripts-csv transcripts.csv \
  --output-root final_datapoints \
  --dry-run
```

If the dry run is correct, remove `--dry-run`:

```bash
python scripts/compose_triplets.py \
  --motion-root motions \
  --audio-root new_audio \
  --transcripts-csv transcripts.csv \
  --output-root final_datapoints
```

## Output

```text
final_datapoints/
  composition_report.csv
  sample_001/
    clip.bvh
    clip.wav
    clip.TextGrid
    transcript.txt
    metadata.json
```

Use `--overwrite` only when intentionally refreshing already generated sample
folders. Custom CSV column names are supported with `--id-column` and
`--text-column`. Run `python scripts/compose_triplets.py --help` for all options.

## Quality checks before training

- Play each `clip.wav` and confirm it is not unnaturally sped up or slowed down.
- Render `clip.bvh` and check that the gesture direction is correct.
- Confirm the transcript text matches the spoken audio exactly.
- Confirm motion and audio end at approximately the same time.
- For word-level training, run a forced aligner and replace the simple
  whole-transcript TextGrid created here with word-level timings.

## Source provenance

This consolidated script was built from the workflow behavior developed in
Sprints 11 and 15:

- `Sprint_11/scripts/merge_generated_audio_trial.py`: fit replacement audio to
  the duration of an existing BVH animation;
- `Sprint_15/generate_location_expanded_dataset.py`: reuse old BVH motion and
  create new transcript/TextGrid datapoints;
- `Sprint_15/copy_generated_audio_to_datapoints.py`: install replacement WAVs;
- `Sprint_15_TTS_TRANSFER_PACKAGE/scripts/`: transfer-package validation and
  audio placement behavior.

Peak analysis and TTS model execution are intentionally not included because
this workflow starts with audio that has already been generated.
