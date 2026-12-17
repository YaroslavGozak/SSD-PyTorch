"""Per-dataset wiring of the ROI ablation (MOT17 person-only vs VisDrone-VID six classes).

Everything dataset specific lives here so that ``open_loop``, ``calibrate``, ``caches`` and
``cost_profile`` stay dataset agnostic: paths, sequence scopes, dataset class, the detector's
COCO->project-label mapping, the profile set and how one frame's GT is split for evaluation.
MOT17 is the default everywhere, so existing invocations behave as before.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset import mot17, visdrone_vid  # noqa: E402
from experiments.roi_ablation_ext.evaluation import ANY_CLASS  # noqa: E402
from experiments.roi_ablation_ext.profiles import PROFILE_SETS, Profile, get_profile  # noqa: E402

GtTriple = Tuple[Dict[str, List], Dict[str, List], Dict[str, List]]


def _pixel_boxes(targets: Dict[str, Any]) -> List[List[float]]:
    height, width = targets["orig_size"]
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return (targets["bboxes"] * scale).tolist()


def frame_gt_person(targets: Dict[str, Any], idx2label: Optional[Dict[int, str]] = None) -> GtTriple:
    """MOT17: one class; GT split (all, difficult flags, real only) in compute_map formats."""
    boxes = _pixel_boxes(targets)
    difficult = [int(v) for v in targets["difficult"].tolist()]
    real = [box for box, flag in zip(boxes, difficult) if not flag]
    return {"person": boxes}, {"person": difficult}, {"person": real}


def frame_gt_multiclass(targets: Dict[str, Any], idx2label: Dict[int, str]) -> GtTriple:
    """VisDrone: GT per project class; class-less ignore regions (label 0) go under ANY_CLASS.

    ``real`` is keyed by class and only holds scored boxes (used for GT-coverage statistics,
    which flatten all classes).
    """
    boxes = _pixel_boxes(targets)
    labels = [int(v) for v in targets["labels"].tolist()]
    flags = [int(v) for v in targets["difficult"].tolist()]
    gt: Dict[str, List] = {}
    difficult: Dict[str, List] = {}
    real: Dict[str, List] = {}
    for box, label, flag in zip(boxes, labels, flags):
        key = idx2label[label] if label > 0 else ANY_CLASS
        if label == 0 and not flag:
            raise ValueError("a box without a class must be an ignore region")
        gt.setdefault(key, []).append(box)
        difficult.setdefault(key, []).append(flag)
        if not flag:
            real.setdefault(key, []).append(box)
    return gt, difficult, real


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    output_root: Path
    manifest: Path
    data_root: Path
    calibration: Tuple[str, ...]
    evaluation: Tuple[str, ...]
    dataset_cls: type
    coco_to_label: Optional[Dict[int, int]]  # None = detector default (MOT17 person only)
    per_class_metrics: bool
    frame_gt_fn: Callable[..., GtTriple]

    @property
    def scopes(self) -> Dict[str, Tuple[str, ...]]:
        return {"calibration": self.calibration, "evaluation": self.evaluation}

    @property
    def cost_dir(self) -> Path:
        return self.output_root / "03_calibration" / "cost"

    @property
    def profiles(self) -> Dict[int, Profile]:
        return PROFILE_SETS[self.name]

    def profile(self, long_side: int) -> Profile:
        return get_profile(long_side, self.name)

    def make_dataset(self, profile: Profile, scope: str, manifest: Path, data_root: Path):
        return self.dataset_cls(manifest, data_root, profile.long_side, splits=[scope],
                                sequences=self.scopes[scope])

    def make_detector(self, weights: Path, **kwargs: Any):
        from experiments.roi_ablation_ext.detector import CocoPersonDetector

        return CocoPersonDetector(weights, coco_to_label=self.coco_to_label, **kwargs)

    def frame_gt(self, targets: Dict[str, Any], idx2label: Dict[int, str]) -> GtTriple:
        return self.frame_gt_fn(targets, idx2label)


def _mot17() -> DatasetSpec:
    root = ROOT / "outputs" / "roi_ablation_ext" / "mot17"
    return DatasetSpec(
        name="mot17",
        output_root=root,
        manifest=root / "manifest" / "frames.jsonl",
        data_root=Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train")),
        calibration=tuple(mot17.CALIBRATION_SEQUENCES),
        evaluation=tuple(mot17.EVALUATION_SEQUENCES),
        dataset_cls=mot17.Mot17Dataset,
        coco_to_label=None,
        per_class_metrics=False,
        frame_gt_fn=frame_gt_person,
    )


def _visdrone() -> DatasetSpec:
    root = ROOT / "outputs" / "roi_ablation_ext" / "visdrone"
    return DatasetSpec(
        name="visdrone",
        output_root=root,
        manifest=root / "manifest" / "frames.jsonl",
        data_root=Path(os.environ.get("VISDRONE_DOWNSAMPLED_ROOT",
                                      r"E:\Datasets\VisDrone2019-VID-val-1344x756")),
        calibration=tuple(visdrone_vid.CALIBRATION_SEQUENCES),
        evaluation=tuple(visdrone_vid.EVALUATION_SEQUENCES),
        dataset_cls=visdrone_vid.VisDroneVidDataset,
        coco_to_label={coco: label for label, coco in visdrone_vid.COCO_INDEX_OF_LABEL.items()},
        per_class_metrics=True,
        frame_gt_fn=frame_gt_multiclass,
    )


SPECS: Dict[str, Callable[[], DatasetSpec]] = {"mot17": _mot17, "visdrone": _visdrone}


def get_spec(name: str = "mot17") -> DatasetSpec:
    try:
        return SPECS[name]()
    except KeyError as exc:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(SPECS)}") from exc
