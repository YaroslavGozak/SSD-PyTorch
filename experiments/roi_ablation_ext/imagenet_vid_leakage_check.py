"""Phase 8.0b: read-only check of train/val overlap in the sampled ImageNet-VID YOLO dataset.

The ``train`` split contains ``e_ILSVRC2015_val_*`` files, i.e. frames of the official ILSVRC
validation videos. This script measures how many ``images/val`` frames are verbatim in train
(same name) and how close the nearest trained frame of the same video is.

    python -m experiments.roi_ablation_ext.imagenet_vid_leakage_check
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("IMAGENET_VID_SAMPLED_ROOT", r"D:\Repositories\Other\imagenet_vid_yolo_sampled"))
OUT = ROOT / "outputs" / "roi_ablation_ext" / "imagenet_vid" / "00_audit" / "leakage.json"
PATTERN = re.compile(r"ILSVRC2015_val_(\d+)_(\d+)")


def group(names):
    out = defaultdict(set)
    for name in names:
        match = PATTERN.match(name)
        out[match.group(1)].add(int(match.group(2)))
    return out


def main() -> None:
    val = [f.rsplit(".", 1)[0] for f in os.listdir(DATA / "images" / "val")]
    train = [re.sub(r"\(\d+\)$", "", f[2:].rsplit(".", 1)[0]) for f in os.listdir(DATA / "images" / "train") if f.startswith("e_ILSVRC2015_val")]
    vs, ts = group(val), group(train)
    exact_frames = len(set(val) & set(train))
    distances = [min(abs(f - g) for g in ts[s]) for s in vs if s in ts for f in vs[s]]
    snippets_identical = {s: sorted(vs[s] & ts[s]) for s in vs if s in ts and vs[s] & ts[s]}
    result = {
        "val_frames": len(val), "val_snippets": len(vs),
        "train_frames_from_official_val_videos": len(train), "train_snippets_from_val_videos": len(ts),
        "val_frames_identical_name_in_train": exact_frames,
        "val_snippets_with_any_train_frame_of_same_video": sum(1 for s in vs if s in ts),
        "val_snippets_with_identical_frames_in_train": len(snippets_identical),
        "nearest_train_frame_distance_percentiles": {f"p{q}": float(np.percentile(distances, q)) for q in (0, 10, 25, 50, 75, 90, 100)},
        "snippets_with_identical_frames": snippets_identical,
    }
    OUT.write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k != "snippets_with_identical_frames"})


if __name__ == "__main__":
    main()
