"""Phase 8.0: read-only audit of the sampled ImageNet-VID YOLO dataset.

Nothing here runs a detector and nothing is tuned. It describes the *val* split (the only
split usable for calibration/evaluation, because the custom yolo26n weights were trained on
``train``) and, label-only, the train split for comparison.

Per snippet (val): frame count, frame-index gaps (is it contiguous?), image sizes, objects
per frame, classes, box size (normalised, and in a 320-long-side model input), empty
frames, camera motion. Globally: class counts, object-size distribution, objects/frame
distribution. Also reads the two training runs' ``args.yaml`` / ``results.csv`` and the
checkpoint hashes.

    python -m experiments.roi_ablation_ext.imagenet_vid_audit
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ROOT = Path(os.environ.get("IMAGENET_VID_SAMPLED_ROOT", r"D:\Repositories\Other\imagenet_vid_yolo_sampled"))
DEFAULT_OUT = ROOT / "outputs" / "roi_ablation_ext" / "imagenet_vid" / "00_audit"
VAL_PATTERN = re.compile(r"^ILSVRC2015_val_(\d+)_(\d+)$")
TRAIN_PATTERN = re.compile(r"^ILSVRC2015_VID_train_(\d+)_ILSVRC2015_train_(\d+)_(\d+)$")
INPUT_LONG_SIDE = 320
STATIC_MEDIAN_SHIFT = 0.0015
STATIC_P90_SHIFT = 0.004


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_name(stem: str):
    match = VAL_PATTERN.match(stem)
    if match:
        return f"val_{match.group(1)}", int(match.group(2))
    match = TRAIN_PATTERN.match(stem)
    if match:
        return f"train_{match.group(1)}_{match.group(2)}", int(match.group(3))
    return None, None


def read_labels(path: Path) -> np.ndarray:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5:
                rows.append([float(value) for value in parts[:5]])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def quantiles(values, qs=(0, 5, 25, 50, 75, 95, 100)) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    return {f"p{q}": float(np.percentile(values, q)) for q in qs} | {"mean": float(values.mean()), "n": int(values.size)}


def camera_motion(paths: List[Path], step: int = 2, max_pairs: int = 12) -> Dict[str, Any]:
    if len(paths) <= step:
        return {"pairs": 0, "label": "n/a"}
    starts = list(range(0, len(paths) - step, max(1, (len(paths) - step) // max_pairs)))
    shifts = []
    for first in starts:
        gray = []
        for index in (first, first + step):
            image = cv2.imread(str(paths[index]), cv2.IMREAD_GRAYSCALE)
            if image is None:
                break
            scale = 320.0 / image.shape[1]
            gray.append(np.float32(cv2.resize(image, (320, max(2, int(round(image.shape[0] * scale)))), interpolation=cv2.INTER_AREA)))
        if len(gray) != 2 or gray[0].shape != gray[1].shape:
            continue
        window = cv2.createHanningWindow(gray[0].shape[::-1], cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(gray[0], gray[1], window)
        shifts.append(float(np.hypot(dx, dy)) / 320.0 / step)
    if not shifts:
        return {"pairs": 0, "label": "n/a"}
    shifts = np.asarray(shifts)
    median, p90 = float(np.median(shifts)), float(np.percentile(shifts, 90))
    label = "moving" if median >= STATIC_MEDIAN_SHIFT else ("static" if p90 < STATIC_P90_SHIFT else "mixed")
    return {"pairs": len(shifts), "step_frames": step, "median_shift_frame_widths_per_frame": median,
            "p90_shift_frame_widths_per_frame": p90, "label": label}


def box_stats(boxes: np.ndarray, width: int, height: int) -> Dict[str, np.ndarray]:
    """Normalised boxes (cls, cx, cy, w, h) -> native px and model-input px (long side 320)."""
    scale = INPUT_LONG_SIDE / float(max(width, height))
    w_px = boxes[:, 3] * width
    h_px = boxes[:, 4] * height
    return {"area_frac": boxes[:, 3] * boxes[:, 4], "w_native": w_px, "h_native": h_px,
            "w_in": w_px * scale, "h_in": h_px * scale}


def audit_split(root: Path, split: str, names: Dict[int, str], with_images: bool, motion: bool) -> Dict[str, Any]:
    images_dir = root / "images" / split
    labels_dir = root / "labels" / split
    snippets: Dict[str, List[Path]] = defaultdict(list)
    unparsed = 0
    for path in sorted(images_dir.iterdir()):
        sid, frame = parse_name(path.stem)
        if sid is None:
            unparsed += 1
            continue
        snippets[sid].append((frame, path))
    out_snippets: Dict[str, Any] = {}
    all_area, all_w_in, all_h_in, all_w_nat, all_h_nat = [], [], [], [], []
    class_counts: Counter = Counter()
    per_frame_counts: List[int] = []
    sizes: Counter = Counter()
    missing_labels = 0
    empty_label_files = 0
    for sid, items in sorted(snippets.items()):
        items.sort()
        frames = [frame for frame, _ in items]
        paths = [path for _, path in items]
        gaps = np.diff(frames) if len(frames) > 1 else np.asarray([])
        size_set = set()
        if with_images:
            for path in paths[:1] + paths[-1:]:
                with Image.open(path) as image:
                    size_set.add(image.size)
        width, height = (sorted(size_set)[0] if size_set else (None, None))
        snippet_counts, snippet_area, snippet_classes = [], [], Counter()
        for path in paths:
            label_path = labels_dir / (path.stem + ".txt")
            if not label_path.exists():
                missing_labels += 1
            boxes = read_labels(label_path)
            if label_path.exists() and boxes.shape[0] == 0:
                empty_label_files += 1
            snippet_counts.append(int(boxes.shape[0]))
            for cls in boxes[:, 0].astype(int):
                snippet_classes[names.get(int(cls), str(cls))] += 1
            if boxes.shape[0]:
                if width:
                    stats = box_stats(boxes, width, height)
                    snippet_area.extend(stats["area_frac"].tolist())
                    all_w_in.extend(stats["w_in"].tolist())
                    all_h_in.extend(stats["h_in"].tolist())
                    all_w_nat.extend(stats["w_native"].tolist())
                    all_h_nat.extend(stats["h_native"].tolist())
                else:
                    snippet_area.extend((boxes[:, 3] * boxes[:, 4]).tolist())
        all_area.extend(snippet_area)
        class_counts.update(snippet_classes)
        per_frame_counts.extend(snippet_counts)
        if width:
            sizes[(width, height)] += len(paths)
        entry = {
            "frames": len(paths), "first_frame": frames[0], "last_frame": frames[-1],
            "contiguous": bool(gaps.size == 0 or (gaps == 1).all()),
            "max_gap": int(gaps.max()) if gaps.size else 0,
            "gap_histogram": {str(k): int(v) for k, v in sorted(Counter(gaps.tolist()).items())},
            "image_size": [width, height] if width else None,
            "objects": int(sum(snippet_counts)),
            "objects_per_frame_mean": float(np.mean(snippet_counts)),
            "empty_frames": int(sum(1 for c in snippet_counts if c == 0)),
            "classes": dict(snippet_classes),
            "median_box_area_frac": float(np.median(snippet_area)) if snippet_area else None,
        }
        if motion and with_images:
            entry["camera_motion"] = camera_motion(paths)
        out_snippets[sid] = entry
    return {
        "split": split,
        "images": int(sum(len(v) for v in snippets.values())),
        "snippets": len(snippets),
        "unparsed_names": unparsed,
        "missing_label_files": missing_labels,
        "empty_label_files": empty_label_files,
        "image_sizes_frames": {f"{w}x{h}": n for (w, h), n in sizes.most_common()},
        "class_counts": {k: v for k, v in class_counts.most_common()},
        "objects_total": int(sum(per_frame_counts)),
        "objects_per_frame": quantiles(per_frame_counts),
        "objects_per_frame_hist": {str(k): v for k, v in sorted(Counter(min(c, 10) for c in per_frame_counts).items())},
        "box_area_fraction": quantiles(all_area),
        "box_w_native_px": quantiles(all_w_nat),
        "box_h_native_px": quantiles(all_h_nat),
        f"box_w_input_px_long_side_{INPUT_LONG_SIDE}": quantiles(all_w_in),
        f"box_h_input_px_long_side_{INPUT_LONG_SIDE}": quantiles(all_h_in),
        "area_fraction_bins": {
            label: int(count) for label, count in zip(
                ["<1%", "1-5%", "5-10%", "10-25%", "25-50%", "50%+"],
                np.histogram(all_area, bins=[0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.01])[0])
        } if all_area else {},
        "snippet_table": out_snippets,
    }


def training_runs(root: Path) -> Dict[str, Any]:
    runs_dir = root / "runs" / "detect" / "runs_imagenet_vid_sampled"
    result = {}
    keys = ("model", "epochs", "imgsz", "batch", "lr0", "optimizer", "seed", "close_mosaic", "pretrained", "fraction", "freeze", "rect", "data")
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        args = yaml.safe_load((run / "args.yaml").read_text())
        with open(run / "results.csv", newline="") as handle:
            rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(handle)]
        best = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
        last = rows[-1]
        weights = {}
        for name in ("best.pt", "last.pt"):
            path = run / "weights" / name
            weights[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
        result[run.name] = {
            "args": {k: args.get(k) for k in keys},
            "epochs_logged": len(rows),
            "last_epoch": {"epoch": last["epoch"], "mAP50": float(last["metrics/mAP50(B)"]), "mAP50-95": float(last["metrics/mAP50-95(B)"]),
                           "precision": float(last["metrics/precision(B)"]), "recall": float(last["metrics/recall(B)"])},
            "best_mAP50_epoch": {"epoch": best["epoch"], "mAP50": float(best["metrics/mAP50(B)"])},
            "wall_time_s_last_epoch": float(last["time"]),
            "weights": weights,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    data = yaml.safe_load((args.root / "imagenet_vid.yaml").read_text())
    names = {int(k): v for k, v in data["names"].items()}
    audit = {
        "root": str(args.root), "dataset_yaml": data, "num_classes": len(names),
        "val": audit_split(args.root, "val", names, with_images=True, motion=True),
        "training_runs": training_runs(args.root),
    }
    if not args.skip_train:
        audit["train_label_only"] = audit_split(args.root, "train", names, with_images=False, motion=False)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "audit.json"
    if target.exists():
        raise FileExistsError(f"{target} exists; refusing to overwrite")
    target.write_text(json.dumps(audit, indent=2))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
