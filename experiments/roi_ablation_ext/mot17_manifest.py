"""Build the MOT17 frame manifest for the ROI ablation extension.

One immutable ``frames.jsonl`` (every frame of every sequence, GT included) plus
``manifest_meta.json`` (policy, split, per-sequence statistics, provenance).

MOT17 ships each sequence three times (DPM/FRCNN/SDP) with identical images and
GT; only the public detections differ. One detector variant is used and
``--verify-duplicates`` proves the others are byte-identical.

Run:
    python -m experiments.roi_ablation_ext.mot17_manifest --verify-duplicates
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dataset.mot17 import (
    CALIBRATION_SEQUENCES,
    CAMERA_MOTION,
    EVALUATION_SEQUENCES,
    GtPolicy,
    load_sequence_frames,
    video_id_from_sequence,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "manifest"
DETECTOR_VARIANTS = ("DPM", "FRCNN", "SDP")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001 - provenance only
        return "unknown"


def verify_duplicates(data_root: Path, video_ids, primary: str):
    """Compare every image and gt.txt of the primary variant with the others."""
    report = {}
    for video_id in video_ids:
        primary_dir = data_root / f"{video_id}-{primary}"
        entry = {"images_compared": 0, "mismatches": [], "gt_identical": {}}
        for other in (v for v in DETECTOR_VARIANTS if v != primary):
            other_dir = data_root / f"{video_id}-{other}"
            if not other_dir.is_dir():
                entry["gt_identical"][other] = None
                continue
            entry["gt_identical"][other] = (
                _sha256(primary_dir / "gt" / "gt.txt") == _sha256(other_dir / "gt" / "gt.txt")
            )
            for image in sorted((primary_dir / "img1").iterdir()):
                counterpart = other_dir / "img1" / image.name
                if (
                    not counterpart.is_file()
                    or image.stat().st_size != counterpart.stat().st_size
                    or _sha256(image) != _sha256(counterpart)
                ):
                    entry["mismatches"].append(f"{other}/{image.name}")
                entry["images_compared"] += 1
        report[video_id] = entry
        print(f"verified {video_id}: {entry['images_compared']} image comparisons, "
              f"{len(entry['mismatches'])} mismatches", flush=True)
    return report


def build(data_root: Path, output_dir: Path, detector: str, verify: bool):
    policy = GtPolicy()
    split_of = {video: "calibration" for video in CALIBRATION_SEQUENCES}
    split_of.update({video: "evaluation" for video in EVALUATION_SEQUENCES})
    missing = [v for v in split_of if not (data_root / f"{v}-{detector}").is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing sequences under {data_root}: {missing}")

    output_dir = Path(output_dir)
    frames_path = output_dir / "frames.jsonl"
    meta_path = output_dir / "manifest_meta.json"
    if frames_path.exists() or meta_path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable manifest in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    sequences = {}
    with frames_path.open("x", encoding="utf-8") as stream:
        for video_id in sorted(split_of):
            sequence_name = f"{video_id}-{detector}"
            info, frames, stats = load_sequence_frames(data_root / sequence_name, policy)
            if video_id_from_sequence(info["name"]) != video_id:
                raise ValueError(f"seqinfo name {info['name']} does not match {video_id}")
            for frame in frames:
                image = f"{sequence_name}/{info['image_dir']}/{frame['frame_index']:06d}{info['image_ext']}"
                if not (data_root / image).is_file():
                    raise FileNotFoundError(f"Missing image {data_root / image}")
                record = {
                    "video_id": video_id,
                    "frame_index": frame["frame_index"],
                    "image": image,
                    "width": info["width"],
                    "height": info["height"],
                    "fps": info["fps"],
                    "split": split_of[video_id],
                    "camera": CAMERA_MOTION[video_id],
                    "gt": frame["gt"],
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            sequences[video_id] = {
                "split": split_of[video_id],
                "camera": CAMERA_MOTION[video_id],
                "frames": info["length"],
                "fps": info["fps"],
                "width": info["width"],
                "height": info["height"],
                "frames_without_scored_gt": sum(
                    1 for frame in frames if not any(b[4] == 0 for b in frame["gt"])
                ),
                **stats,
            }
            print(f"{video_id}: {info['length']} frames, {stats}", flush=True)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "data_root": str(data_root),
        "detector_variant_used": detector,
        "gt_policy": policy.to_dict(),
        "gt_policy_notes": (
            "Scored GT: class 1 with visibility >= min_visibility. Ignore regions "
            "(not FN, and a detection matching one after real GT is not FP): "
            "classes 2/7/8/12 and pedestrians below min_visibility. Other classes "
            "are discarded. Boxes are clipped to the frame; no 1-based offset applied."
        ),
        "splits": {
            "calibration": list(CALIBRATION_SEQUENCES),
            "evaluation": list(EVALUATION_SEQUENCES),
        },
        "camera_motion_source": "MOT16/17 paper sequence table; to be confirmed visually",
        "sequences": sequences,
        "total_frames": sum(item["frames"] for item in sequences.values()),
        "frames_jsonl_sha256": _sha256(frames_path),
        "duplicate_variants_verification": (
            verify_duplicates(data_root, sorted(split_of), detector) if verify else "not run"
        ),
        "python": platform.python_version(),
        "command": " ".join(sys.argv),
    }
    with meta_path.open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
    print(f"Wrote {frames_path} and {meta_path}", flush=True)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--detector", choices=DETECTOR_VARIANTS, default="FRCNN")
    parser.add_argument("--verify-duplicates", action="store_true")
    args = parser.parse_args(argv)
    build(args.data_root, args.output_dir, args.detector, args.verify_duplicates)


if __name__ == "__main__":
    main()
