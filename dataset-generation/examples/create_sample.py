"""Generate a small, synthetic BVH/WAV pair. No recordings or downloads required."""

import csv
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "inputs" / "demo"
SAMPLE_ID = "demo_001"
HEADER = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Arm
  {
    OFFSET 1 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 1 0 0
    }
  }
}
MOTION
Frames: 20
Frame Time: 0.05
"""


def create_sample(folder: Path) -> None:
    if folder.exists():
        raise SystemExit(f"Folder already exists: {folder}. No files changed.")
    folder.mkdir(parents=True)
    motion = folder / "motions"
    audio = folder / "new_audio"
    motion.mkdir()
    audio.mkdir()

    # A single arm rotates over 20 frames. This skeleton is only for the composer.
    frames = [f"0 0 0 0 0 0 {5 * min(i, 19 - i)} 0 0" for i in range(20)]
    (motion / f"{SAMPLE_ID}.bvh").write_text(
        HEADER + "\n".join(frames) + "\n", encoding="ascii"
    )

    # 1.25 seconds of mono silence, deliberately longer than the animation.
    with wave.open(str(audio / f"{SAMPLE_ID}.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(20000 * 2))

    with (folder / "transcripts.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["sample_id", "new_transcript"])
        writer.writerow([SAMPLE_ID, "[silence]"])


if __name__ == "__main__":
    create_sample(SAMPLE)
    print(f"Created synthetic inputs in {SAMPLE}")
