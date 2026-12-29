"""Import one of the take_002 NPZ files into Blender via its BVH importer.

Usage inside Blender:

    blender --python blender_import_npz.py -- take_002_pixel_claps_long.npz
    blender --python blender_import_npz.py -- take_002_claps_long_bundle.npz --sample whatsapp

The NPZ stores the original BVH text, so this script writes a temporary BVH and
then calls Blender's native BVH importer.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import a packed BVH NPZ into Blender.")
    parser.add_argument("npz", help="Path to the NPZ file.")
    parser.add_argument(
        "--sample",
        choices=("pixel", "whatsapp"),
        default=None,
        help="Sample to import from the bundle NPZ. Ignored for single-sample NPZs.",
    )
    parser.add_argument(
        "--target",
        default=None,
        help=(
            "Optional path for the reconstructed BVH. When used outside Blender, "
            "the script writes this file and exits."
        ),
    )
    parser.add_argument("--scale", type=float, default=1.0, help="BVH import scale.")
    return parser.parse_args()


def scalar_string(value) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def bvh_text_from_npz(npz_path: Path, sample: str | None) -> str:
    with np.load(npz_path, allow_pickle=False) as data:
        if "bvh_text" in data.files:
            return scalar_string(data["bvh_text"])

        if sample is None:
            sample = "pixel"
        key = f"{sample}_bvh_text"
        if key not in data.files:
            available = ", ".join(data.files)
            raise SystemExit(f"Could not find {key!r} in {npz_path}. Keys: {available}")
        return scalar_string(data[key])


def import_bvh_in_blender(bvh_path: Path, scale: float) -> None:
    try:
        import bpy  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "This script must be run from Blender's Python, for example: "
            "blender --python blender_import_npz.py -- take_002_pixel_claps_long.npz"
        ) from exc

    bpy.ops.import_anim.bvh(
        filepath=str(bvh_path),
        target="ARMATURE",
        global_scale=scale,
        frame_start=1,
        use_fps_scale=True,
        update_scene_fps=True,
        update_scene_duration=True,
    )


def main() -> None:
    args = parse_args()
    npz_path = Path(args.npz).resolve()
    bvh_text = bvh_text_from_npz(npz_path, args.sample)

    if args.target:
        bvh_path = Path(args.target).resolve()
        bvh_path.parent.mkdir(parents=True, exist_ok=True)
        bvh_path.write_text(bvh_text, encoding="utf-8")
        try:
            import bpy  # type: ignore
        except ImportError:
            print(f"Wrote reconstructed BVH: {bvh_path}")
            return
        import_bvh_in_blender(bvh_path, args.scale)
        return

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".bvh",
        encoding="utf-8",
        delete=False,
    ) as handle:
        handle.write(bvh_text)
        temp_path = Path(handle.name)

    import_bvh_in_blender(temp_path, args.scale)


if __name__ == "__main__":
    main()
