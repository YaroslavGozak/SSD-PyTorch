"""MOT17 sequence reader, GT policy and dataset for the ROI ablation extension.

Reads the original MOTChallenge layout (``seqinfo.ini``, ``img1/``, ``gt/gt.txt``)
and exposes it through the same ``__getitem__`` contract as
``YoloImageNetVidDataset`` (``im_tensor, targets, filename``) so the existing
pipeline helpers (``extract_gt_for_map``, crop conversion, ...) keep working.

Differences from the VID loader, on purpose:
  * frames without counted GT are kept (every frame of a sequence is kept);
  * sequence membership and order come from an explicit manifest, not filenames;
  * the resize target is a per-sequence, stride-aligned (H, W): aspect preserving
    up to a short-side snap to a multiple of ``stride`` (see ``stride_aligned_hw``);
  * tensors are float32 in [0, 1], RGB, no mean/std normalization.
"""

from __future__ import annotations

import configparser
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms import InterpolationMode

PERSON_LABEL = 1
CLASSES = ["background", "person"]

# MOT17 ``gt.txt`` classes (MOTChallenge): 1 pedestrian, 2 person on vehicle,
# 3 car, 4 bicycle, 5 motorbike, 6 non-motorized vehicle, 7 static person,
# 8 distractor, 9 occluder, 10 occluder on the ground, 11 occluder full,
# 12 reflection.
IGNORE_CODES = {"": 0, "distractor_class": 1, "low_visibility": 2, "not_considered": 3}

# Sequence-level splits (by sequence, never by frame). Fixed before any detector run.
CALIBRATION_SEQUENCES = ("MOT17-09", "MOT17-10")
EVALUATION_SEQUENCES = ("MOT17-02", "MOT17-04", "MOT17-05", "MOT17-11", "MOT17-13")
# Camera motion is NOT stored in the dataset files; taken from the MOT16/17
# paper's sequence table and to be confirmed visually (see render_gt_video).
CAMERA_MOTION = {
    "MOT17-02": "static",
    "MOT17-04": "static",
    "MOT17-05": "moving",
    "MOT17-09": "static",
    "MOT17-10": "moving",
    "MOT17-11": "moving",
    "MOT17-13": "moving",
}


@dataclass(frozen=True)
class GtPolicy:
    """Which MOT17 GT rows are scored, ignored, or discarded."""

    pedestrian_classes: Tuple[int, ...] = (1,)
    ignore_classes: Tuple[int, ...] = (2, 7, 8, 12)
    min_visibility: float = 0.25

    def classify(self, cls: int, flag: int, visibility: float) -> Optional[str]:
        """Return None (discard), '' (scored GT) or an ignore reason."""
        if cls in self.ignore_classes:
            return "distractor_class"
        if cls in self.pedestrian_classes:
            if int(flag) == 0:
                return "not_considered"
            if float(visibility) < self.min_visibility:
                return "low_visibility"
            return ""
        return None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_seqinfo(path: Path) -> Dict[str, Any]:
    parser = configparser.ConfigParser()
    if not parser.read(str(path)):
        raise FileNotFoundError(f"Cannot read seqinfo: {path}")
    section = parser["Sequence"]
    return {
        "name": section["name"],
        "fps": float(section["frameRate"]),
        "length": int(section["seqLength"]),
        "width": int(section["imWidth"]),
        "height": int(section["imHeight"]),
        "image_dir": section.get("imDir", "img1"),
        "image_ext": section.get("imExt", ".jpg"),
    }


def video_id_from_sequence(name: str) -> str:
    """``MOT17-04-FRCNN`` -> ``MOT17-04`` (detector variants share images/GT)."""
    parts = name.split("-")
    return "-".join(parts[:2]) if len(parts) >= 3 else name


def load_sequence_frames(
    sequence_dir: Path, policy: GtPolicy
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, int]]:
    """Return (seqinfo, per-frame records, statistics) for one sequence.

    Every frame 1..seqLength gets a record, even with no GT. Boxes are clipped
    to the frame; boxes with clipped width or height < 1 px are discarded and
    counted. Box format in the record is ``[x1, y1, x2, y2, ignore_code,
    track_id, visibility]``; ``ignore_code`` 0 means scored GT.
    """
    info = parse_seqinfo(sequence_dir / "seqinfo.ini")
    width, height = info["width"], info["height"]
    gt_path = sequence_dir / "gt" / "gt.txt"
    rows = np.loadtxt(str(gt_path), delimiter=",", ndmin=2) if gt_path.is_file() else np.zeros((0, 9))
    stats = {
        "gt_scored": 0,
        "ignore_distractor_class": 0,
        "ignore_low_visibility": 0,
        "ignore_not_considered": 0,
        "discarded_other_class": 0,
        "discarded_degenerate": 0,
        "clipped": 0,
    }
    by_frame: Dict[int, List[List[float]]] = {}
    for frame, track_id, x, y, w, h, flag, cls, visibility in rows[:, :9]:
        reason = policy.classify(int(cls), int(flag), float(visibility))
        if reason is None:
            stats["discarded_other_class"] += 1
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w), min(float(height), y + h)
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            stats["discarded_degenerate"] += 1
            continue
        if (x1, y1, x2, y2) != (x, y, x + w, y + h):
            stats["clipped"] += 1
        stats["gt_scored" if reason == "" else f"ignore_{reason}"] += 1
        by_frame.setdefault(int(frame), []).append(
            [x1, y1, x2, y2, IGNORE_CODES[reason], int(track_id), float(visibility)]
        )
    frames = []
    for frame_index in range(1, info["length"] + 1):
        boxes = sorted(by_frame.get(frame_index, []), key=lambda b: (b[5], b[0], b[1]))
        frames.append({"frame_index": frame_index, "gt": boxes})
    return info, frames, stats


def stride_aligned_hw(
    frame_hw: Tuple[int, int], long_side: int, stride: int = 32
) -> Tuple[int, int]:
    """Aspect-preserving target size whose short side is snapped to ``stride``.

    The long side is exactly ``long_side`` (must be a multiple of ``stride``).
    The short side is the nearest multiple of ``stride`` in log-ratio terms
    (ties round up), i.e. a mild anisotropic stretch of at most ~7% for 16:9
    and 4:3 sources, instead of padding. Returns (H, W).
    """
    if long_side % stride:
        raise ValueError(f"long_side {long_side} is not a multiple of {stride}")
    height, width = int(frame_hw[0]), int(frame_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid frame size {frame_hw}")
    scale = long_side / float(max(height, width))
    short_raw = min(height, width) * scale
    lower = max(stride, int(math.floor(short_raw / stride)) * stride)
    upper = max(stride, int(math.ceil(short_raw / stride)) * stride)
    if lower == upper:
        short = lower
    else:
        down = abs(math.log(lower / short_raw))
        up = abs(math.log(upper / short_raw))
        short = upper if up <= down + 1e-12 else lower
    return (long_side, short) if height >= width else (short, long_side)


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def native_capped_long_side(frame_hw: Tuple[int, int], long_side: int, stride: int = 32) -> int:
    """Never upscale: cap the model long side at the frame's own long side (floored to stride).

    Only matters for profiles larger than a sequence (e.g. long side 1920 vs the 640x480
    MOT17-05, which then stays at 640x480). Profiles <= 640 are unaffected on MOT17.
    """
    native = (max(int(frame_hw[0]), int(frame_hw[1])) // stride) * stride
    return min(int(long_side), max(stride, native))


class Mot17Dataset(Dataset):
    """Frame dataset over a MOT17 manifest (``frames.jsonl``).

    Args:
        manifest_path: JSONL produced by ``roi_ablation_ext.mot17_manifest``.
        data_root: directory holding ``MOT17-XX-<DET>/img1`` (manifest ``image``
            paths are relative to it).
        long_side: model long side (e.g. 320, 640 or 1920); short side is stride-aligned;
            never above a sequence's own long side (see ``native_capped_long_side``).
        splits / sequences: optional filters; manifest order is preserved.
    """

    def __init__(
        self,
        manifest_path: Path,
        data_root: Path,
        long_side: int,
        splits: Optional[Iterable[str]] = None,
        sequences: Optional[Iterable[str]] = None,
        stride: int = 32,
    ):
        self.data_root = Path(data_root)
        self.long_side = int(long_side)
        self.stride = int(stride)
        self.classes = list(CLASSES)
        self.label2idx = {name: index for index, name in enumerate(self.classes)}
        self.idx2label = {index: name for index, name in enumerate(self.classes)}
        split_filter = set(splits) if splits is not None else None
        sequence_filter = set(sequences) if sequences is not None else None
        records = read_manifest(manifest_path)
        self.images_info: List[Dict[str, Any]] = []
        previous_video, frames_in_video = None, 0
        for record in records:
            if split_filter is not None and record["split"] not in split_filter:
                continue
            if sequence_filter is not None and record["video_id"] not in sequence_filter:
                continue
            if record["video_id"] != previous_video:
                previous_video, frames_in_video = record["video_id"], 0
            self.images_info.append({
                **record,
                "filename": str((self.data_root / record["image"]).resolve()),
                "is_first_frame": frames_in_video == 0,
                "input_hw": stride_aligned_hw(
                    (record["height"], record["width"]),
                    native_capped_long_side(
                        (record["height"], record["width"]), self.long_side, self.stride
                    ),
                    self.stride,
                ),
            })
            frames_in_video += 1
        if not self.images_info:
            raise ValueError("No manifest frames selected")

    def __len__(self) -> int:
        return len(self.images_info)

    def input_hw_for(self, video_id: str) -> Tuple[int, int]:
        for info in self.images_info:
            if info["video_id"] == video_id:
                return info["input_hw"]
        raise KeyError(video_id)

    def __getitem__(self, index: int):
        info = self.images_info[index]
        image = read_image(info["filename"])  # RGB uint8, CHW
        orig_h, orig_w = int(image.shape[-2]), int(image.shape[-1])
        if (orig_h, orig_w) != (info["height"], info["width"]):
            raise ValueError(
                f"Image {info['filename']} is {(orig_h, orig_w)}, manifest says "
                f"{(info['height'], info['width'])}"
            )
        original = image.clone()
        height, width = info["input_hw"]
        resized = TF.resize(
            image, [height, width], interpolation=InterpolationMode.BILINEAR, antialias=True
        )
        tensor = resized.float() / 255.0

        gt = info["gt"]
        if gt:
            boxes = torch.tensor([g[:4] for g in gt], dtype=torch.float32)
            boxes = boxes / boxes.new_tensor([orig_w, orig_h, orig_w, orig_h])
            ignore_code = torch.tensor([int(g[4]) for g in gt], dtype=torch.int64)
            track_ids = torch.tensor([int(g[5]) for g in gt], dtype=torch.int64)
            visibility = torch.tensor([float(g[6]) for g in gt], dtype=torch.float32)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            ignore_code = torch.zeros((0,), dtype=torch.int64)
            track_ids = torch.zeros((0,), dtype=torch.int64)
            visibility = torch.zeros((0,), dtype=torch.float32)
        targets = {
            "bboxes": boxes,  # normalized XYXY, like the VID dataset after its transform
            "labels": torch.full((len(gt),), PERSON_LABEL, dtype=torch.int64),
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
