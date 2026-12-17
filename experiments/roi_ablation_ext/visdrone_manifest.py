"""Build the VisDrone-VID frame manifest for the ROI ablation extension.

One immutable ``frames.jsonl`` (every frame of the selected sequences, GT included) plus
``manifest_meta.json`` (policy, split, per-sequence statistics, provenance). The camera
label of each sequence comes from ``visdrone_audit`` (``00_audit/camera_motion.json``).

Run:
    python -m experiments.roi_ablation_ext.visdrone_audit
    python -m experiments.roi_ablation_ext.visdrone_manifest
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from dataset.visdrone_vid import (
    ASSUMED_FPS,
    PROCESSING_SIZE,
    CALIBRATION_SEQUENCES,
    EVALUATION_SEQUENCES,
    GtPolicy,
    load_sequence_frames,
)
from experiments.roi_ablation_ext.mot17_manifest import _git_commit, _sha256

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(os.environ.get("VISDRONE_ROOT", r"E:\Datasets\VisDrone2019-VID-val"))
DEFAULT_IMAGES = Path(os.environ.get("VISDRONE_DOWNSAMPLED_ROOT", r"E:\Datasets\VisDrone2019-VID-val-1344x756"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "manifest"
DEFAULT_CAMERA = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "00_audit" / "camera_motion.json"


def build(data_root: Path, image_root: Path, output_dir: Path, camera_path: Path):
    policy = GtPolicy()
    split_of = {video: "calibration" for video in CALIBRATION_SEQUENCES}
    split_of.update({video: "evaluation" for video in EVALUATION_SEQUENCES})
    if len(split_of) != len(CALIBRATION_SEQUENCES) + len(EVALUATION_SEQUENCES):
        raise ValueError("A sequence is in both splits")
    missing = [v for v in split_of if not (image_root / "sequences" / v).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing sequences under {data_root}: {missing}")
    camera = json.loads(Path(camera_path).read_text(encoding="utf-8"))

    output_dir = Path(output_dir)
    frames_path = output_dir / "frames.jsonl"
    meta_path = output_dir / "manifest_meta.json"
    if frames_path.exists() or meta_path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable manifest in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    sequences = {}
    with frames_path.open("x", encoding="utf-8") as stream:
        for video_id in sorted(split_of):
            info, frames, stats = load_sequence_frames(
                data_root, video_id, policy, image_root=image_root, target_size=PROCESSING_SIZE)
            for frame in frames:
                record = {
                    "video_id": video_id,
                    "frame_index": frame["frame_index"],
                    "image": frame["image"],
                    "width": info["width"],
                    "height": info["height"],
                    "fps": info["fps"],
                    "split": split_of[video_id],
                    "camera": camera[video_id]["label"],
                    "gt": frame["gt"],
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            sequences[video_id] = {
                "split": split_of[video_id],
                "camera": camera[video_id],
                "frames": info["length"],
                "width": info["width"],
                "height": info["height"],
                "source_width": info["source_width"],
                "source_height": info["source_height"],
                "annotations_sha256": _sha256(data_root / "annotations" / f"{video_id}.txt"),
                "frames_without_scored_gt": sum(
                    1 for frame in frames if not any(b[4] == 0 for b in frame["gt"])
                ),
                **stats,
            }
            print(f"{video_id}: {info['length']} frames, scored={stats['gt_scored']}", flush=True)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "annotations_root": str(data_root),
        "data_root": str(image_root),
        "processing_size_wh": list(PROCESSING_SIZE),
        "downsample_meta": json.loads((image_root / "downsample_meta.json").read_text(encoding="utf-8")),
        "gt_policy": policy.to_dict(),
        "gt_policy_notes": (
            "Scored GT: pedestrian+people -> person, bicycle, car+van -> car, truck, bus, "
            "motor -> motorcycle, unless heavily occluded (occlusion 2 -> ignore). Ignore "
            "regions (not FN; a detection matched to one after real GT is not FP): official "
            "ignored regions (category 0 / score 0), tricycle, awning-tricycle, others, and "
            "heavily occluded objects. Ignore regions without a project class apply to every "
            "class. GT boxes are scaled to the processing size, then clipped to the frame."
        ),
        "label_space": ["background", "person", "bicycle", "car", "motorcycle", "bus", "truck"],
        "splits": {
            "calibration": list(CALIBRATION_SEQUENCES),
            "evaluation": list(EVALUATION_SEQUENCES),
        },
        "split_notes": (
            "Only VisDrone2019-VID-val is available locally (7 sequences); split by sequence. "
            "Parameters may be tuned on calibration sequences only."
        ),
        "fps_note": f"No frame rate in the release; {ASSUMED_FPS:g} fps assumed for playback only.",
        "camera_motion_source": "phase-correlation estimate, see 00_audit/camera_motion.json",
        "sequences": sequences,
        "total_frames": sum(item["frames"] for item in sequences.values()),
        "frames_jsonl_sha256": _sha256(frames_path),
        "python": platform.python_version(),
        "command": " ".join(sys.argv),
    }
    with meta_path.open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
    print(f"Wrote {frames_path} and {meta_path}", flush=True)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="official annotations")
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES, help="frames at the processing size")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--camera-motion", type=Path, default=DEFAULT_CAMERA)
    args = parser.parse_args(argv)
    build(args.data_root, args.image_root, args.output_dir, args.camera_motion)


if __name__ == "__main__":
    main()
