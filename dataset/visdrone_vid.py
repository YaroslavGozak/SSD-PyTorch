"""VisDrone2019-VID reader, GT policy and dataset for the ROI ablation extension.

Layout read (the official release):
    <root>/sequences/<seq>/0000001.jpg ...
    <root>/annotations/<seq>.txt     one row per object:
        frame, target_id, x, y, w, h, score(1 = counted, 0 = ignored region),
        category, truncation (0/1), occlusion (0 none / 1 partial / 2 heavy)

Categories: 0 ignored region, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van,
6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.

The COCO-pretrained detector only knows some of them, so classes are mapped onto a
six-class project label space (see ``PROJECT_CLASSES``) and the rest become ignore
regions (not FN, and a detection that lands on one after matching real GT is not FP).

``VisDroneVidDataset`` reuses ``Mot17Dataset`` (manifest handling, stride-aligned
native-capped input size) and only changes how GT is turned into tensors:
every GT box carries a project label.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from torchvision.io import read_image
from torchvision.transforms import InterpolationMode
from PIL import Image

from dataset.mot17 import Mot17Dataset, stride_aligned_hw  # noqa: F401  (re-exported)

# Project label ids (0 = background, as in the other datasets of this repo).
PROJECT_CLASSES = ["background", "person", "bicycle", "car", "motorcycle", "bus", "truck"]
LABEL_OF_NAME = {name: index for index, name in enumerate(PROJECT_CLASSES)}
# COCO-80 indices the detector will report for each project label (used from phase 7.2).
COCO_INDEX_OF_LABEL = {1: 0, 2: 1, 3: 2, 4: 3, 5: 5, 6: 7}

VISDRONE_CATEGORIES = {
    0: "ignored_region", 1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor", 11: "others",
}
# VisDrone category -> project class name; categories absent here are ignore regions.
SCORED_CATEGORY_TO_CLASS = {
    1: "person", 2: "person", 3: "bicycle", 4: "car", 5: "car", 6: "truck", 9: "bus", 10: "motorcycle",
}
# No COCO counterpart (tricycles are three-wheeled, 'others' is a catch-all): ignored.
DISTRACTOR_CATEGORIES = (7, 8, 11)

IGNORE_CODES = {"": 0, "distractor_class": 1, "low_visibility": 2, "not_considered": 3}
# Occlusion level -> a visibility proxy stored in the manifest (0..1; 2 = heavy, > 50 % hidden).
OCCLUSION_VISIBILITY = {0: 1.0, 1: 0.75, 2: 0.25}

# Fixed sequence-level split (by sequence, never by frame). Provisional until the audit is
# reviewed: see experiments/roi_ablation_ext/visdrone_audit.py and 00_audit/AUDIT.md.
CALIBRATION_SEQUENCES = ("uav0000182_00000_v", "uav0000339_00001_v")
EVALUATION_SEQUENCES = (
    "uav0000086_00000_v", "uav0000117_02622_v", "uav0000137_00458_v", "uav0000305_00000_v",
)
# Dropped by the user after the audit: a 4K source whose objects shrink to a median of
# ~13 px at the processing size (67 % under 16 px), so the full-frame baseline is nearly blind.
EXCLUDED_SEQUENCES = ("uav0000268_05773_v",)
# The official VID release carries no frame rate; VisDrone-VID clips are nominally 30 fps.
# Only used for video playback and the time axis of plots, never for any metric.
ASSUMED_FPS = 30.0
# All sequences are processed at one size: the smallest frame size shared by the release
# (every sequence is exactly 16:9, so this is a uniform downscale). Calibration and
# evaluation sequences then see the same pixel scale. (width, height)
PROCESSING_SIZE = (1344, 756)
IMAGE_SUFFIXES = (".jpg", ".png")


@dataclass(frozen=True)
class GtPolicy:
    """Which VisDrone rows are scored, ignored, or discarded."""

    scored_categories: Tuple[int, ...] = tuple(sorted(SCORED_CATEGORY_TO_CLASS))
    distractor_categories: Tuple[int, ...] = DISTRACTOR_CATEGORIES
    # Heavily occluded (> 50 %) objects become ignore regions (MOT17 analogue: vis < 0.25).
    ignore_occlusion_at_least: int = 2
    category_to_class: Dict[int, str] = field(default_factory=lambda: dict(SCORED_CATEGORY_TO_CLASS))

    def classify(self, category: int, score_flag: int, occlusion: int) -> Optional[str]:
        """Return None (discard), '' (scored GT) or an ignore reason."""
        if int(category) == 0 or int(score_flag) == 0:
            return "not_considered"
        if int(category) in self.distractor_categories:
            return "distractor_class"
        if int(category) in self.scored_categories:
            if int(occlusion) >= self.ignore_occlusion_at_least:
                return "low_visibility"
            return ""
        return None

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["category_to_class"] = {str(k): v for k, v in self.category_to_class.items()}
        return out


def list_sequences(root: Path) -> List[str]:
    return sorted(p.name for p in (Path(root) / "sequences").iterdir() if p.is_dir())


def sequence_images(root: Path, sequence: str) -> List[Path]:
    directory = Path(root) / "sequences" / sequence
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def frame_size(root: Path, sequence: str) -> Tuple[int, int]:
    """(width, height) read from the first image header, checked against the last."""
    paths = sequence_images(root, sequence)
    if not paths:
        raise FileNotFoundError(f"No images in {Path(root) / 'sequences' / sequence}")
    sizes = set()
    for path in (paths[0], paths[-1]):
        with Image.open(path) as image:
            sizes.add(image.size)
    if len(sizes) != 1:
        raise ValueError(f"{sequence}: first/last frame sizes differ {sizes}")
    return sizes.pop()


def load_sequence_frames(
    root: Path,
    sequence: str,
    policy: GtPolicy,
    image_root: Optional[Path] = None,
    target_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, int]]:
    """Return (info, per-frame records, statistics) for one sequence.

    ``root`` holds the official annotations (and original images). With ``image_root`` and
    ``target_size=(W, H)`` the frames are the downscaled copies in ``image_root`` (see
    ``visdrone_downsample``); GT is scaled from the original size to ``target_size`` first,
    then clipped, so the clipping/degenerate-box rules apply at the processing scale.

    Every image gets a record, even with no GT. Boxes are clipped to the frame; boxes
    with clipped width or height < 1 px are discarded and counted. GT box format:
    ``[x1, y1, x2, y2, ignore_code, track_id, visibility, project_label]``; ``ignore_code``
    0 means scored GT. Ignore regions carry label 0 when they have no project class.
    """
    root = Path(root)
    orig_width, orig_height = frame_size(root, sequence)
    if target_size is None:
        images = sequence_images(root, sequence)
        width, height = orig_width, orig_height
    else:
        if image_root is None:
            raise ValueError("target_size requires image_root")
        images = sequence_images(Path(image_root), sequence)
        width, height = int(target_size[0]), int(target_size[1])
        if frame_size(Path(image_root), sequence) != (width, height):
            raise ValueError(f"{sequence}: images in {image_root} are not {width}x{height}")
        if len(images) != len(sequence_images(root, sequence)):
            raise ValueError(f"{sequence}: downscaled frame count differs from the original")
    scale_x, scale_y = width / orig_width, height / orig_height
    rows = np.loadtxt(str(root / "annotations" / f"{sequence}.txt"), delimiter=",", ndmin=2, dtype=np.int64)
    stats = {
        "gt_scored": 0,
        "ignore_distractor_class": 0,
        "ignore_low_visibility": 0,
        "ignore_not_considered": 0,
        "discarded_other_class": 0,
        "discarded_degenerate": 0,
        "clipped": 0,
    }
    for name in sorted(set(SCORED_CATEGORY_TO_CLASS.values())):
        stats[f"scored_{name}"] = 0
    by_frame: Dict[int, List[List[float]]] = {}
    for frame, track_id, x, y, w, h, score_flag, category, _truncation, occlusion in rows[:, :10]:
        reason = policy.classify(int(category), int(score_flag), int(occlusion))
        if reason is None:
            stats["discarded_other_class"] += 1
            continue
        bx1, by1 = float(x) * scale_x, float(y) * scale_y
        bx2, by2 = float(x + w) * scale_x, float(y + h) * scale_y
        x1, y1 = max(0.0, bx1), max(0.0, by1)
        x2, y2 = min(float(width), bx2), min(float(height), by2)
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            stats["discarded_degenerate"] += 1
            continue
        if (x1, y1, x2, y2) != (bx1, by1, bx2, by2):
            stats["clipped"] += 1
        class_name = policy.category_to_class.get(int(category))
        label = LABEL_OF_NAME[class_name] if class_name else 0
        stats["gt_scored" if reason == "" else f"ignore_{reason}"] += 1
        if reason == "":
            stats[f"scored_{class_name}"] += 1
        by_frame.setdefault(int(frame), []).append(
            [x1, y1, x2, y2, IGNORE_CODES[reason], int(track_id),
             OCCLUSION_VISIBILITY.get(int(occlusion), 1.0), label]
        )
    frames = []
    for index, path in enumerate(images, start=1):
        if int(path.stem) != index:
            raise ValueError(f"{sequence}: image {path.name} is not frame {index}")
        boxes = sorted(by_frame.get(index, []), key=lambda b: (b[5], b[0], b[1]))
        frames.append({"frame_index": index, "image": f"sequences/{sequence}/{path.name}", "gt": boxes})
    extra = sorted(set(by_frame) - {f["frame_index"] for f in frames})
    if extra:
        raise ValueError(f"{sequence}: annotations for frames without images: {extra[:5]}")
    info = {
        "name": sequence, "width": width, "height": height, "length": len(images), "fps": ASSUMED_FPS,
        "source_width": orig_width, "source_height": orig_height,
        "scale": [scale_x, scale_y],
    }
    return info, frames, stats


class VisDroneVidDataset(Mot17Dataset):
    """Manifest-driven VisDrone-VID frames; GT tensors carry per-box project labels."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.classes = list(PROJECT_CLASSES)
        self.label2idx = {name: index for index, name in enumerate(self.classes)}
        self.idx2label = {index: name for index, name in enumerate(self.classes)}

    def __getitem__(self, index: int):
        info = self.images_info[index]
        image = read_image(info["filename"])
        orig_h, orig_w = int(image.shape[-2]), int(image.shape[-1])
        if (orig_h, orig_w) != (info["height"], info["width"]):
            raise ValueError(
                f"Image {info['filename']} is {(orig_h, orig_w)}, manifest says "
                f"{(info['height'], info['width'])}"
            )
        original = image.clone()
        height, width = info["input_hw"]
        resized = TF.resize(image, [height, width], interpolation=InterpolationMode.BILINEAR, antialias=True)
        tensor = resized.float() / 255.0

        gt = info["gt"]
        if gt:
            boxes = torch.tensor([g[:4] for g in gt], dtype=torch.float32)
            boxes = boxes / boxes.new_tensor([orig_w, orig_h, orig_w, orig_h])
            ignore_code = torch.tensor([int(g[4]) for g in gt], dtype=torch.int64)
            track_ids = torch.tensor([int(g[5]) for g in gt], dtype=torch.int64)
            visibility = torch.tensor([float(g[6]) for g in gt], dtype=torch.float32)
            labels = torch.tensor([int(g[7]) for g in gt], dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            ignore_code = torch.zeros((0,), dtype=torch.int64)
            track_ids = torch.zeros((0,), dtype=torch.int64)
            visibility = torch.zeros((0,), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        targets = {
            "bboxes": boxes,  # normalized XYXY
            "labels": labels,  # project label per box (0 = ignore region without a class)
            "difficult": (ignore_code > 0).to(torch.int64),
            "ignore_code": ignore_code,
            "track_ids": track_ids,
            "visibility": visibility,
            "orig_size": (orig_h, orig_w),
            "video_id": info["video_id"],
            "frame_idx": info["frame_index"],
            "is_first_frame": info["is_first_frame"],
            "orig_frame_rgb_u8": original,
            "orig_frame_hw": (orig_h, orig_w),
        }
        return tensor, targets, info["filename"]
