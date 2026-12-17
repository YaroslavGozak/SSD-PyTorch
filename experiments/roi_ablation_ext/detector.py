"""COCO-pretrained YOLO26n as a person-only detector for the ROI ablation extension.

Interface-compatible with ``tools.helpers.pipeline.run_model_inference``:
``model(images)`` takes a float BCHW tensor in [0, 1] and returns
``(None, [{"boxes": normalized xyxy, "labels": int64, "scores": float}])``,
with every label equal to 1 (``person``), matching ``Mot17Dataset.idx2label``.

Why a dedicated class instead of ``model.model_adapters.YoloV8Adapter``:
the adapter has no class filter and would emit all 80 COCO labels. Filtering
inside ``predict(classes=[0])`` happens before the detection cap and keeps the
existing adapter untouched.

Tensor input to Ultralytics must have H and W divisible by 32; otherwise
Ultralytics raises (verified for 8.4.60), so misaligned crops fail loudly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "experiments" / "roi_ablation_ext" / "weights" / "yolo26n.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
COCO_PERSON_INDEX = 0
PERSON_LABEL = 1
# COCO class index -> project label. The default keeps the MOT17 person-only behaviour byte-identical;
# VisDrone passes dataset.visdrone_vid.COCO_TO_LABEL (person/bicycle/car/motorcycle/bus/truck).
PERSON_ONLY: Dict[int, int] = {COCO_PERSON_INDEX: PERSON_LABEL}
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Frozen detector settings for this experiment (not tuned on any evaluation data).
EVALUATION_CONF = 0.01   # quality threshold; ROI-forming confidence is calibrated separately
NMS_IOU = 0.45           # Ultralytics arg (unused by the NMS-free head); pipeline NMS uses 0.45 too
MAX_DETECTIONS = 200


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CocoPersonDetector:
    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS,
        conf_threshold: float = EVALUATION_CONF,
        iou_threshold: float = NMS_IOU,
        max_detections: int = MAX_DETECTIONS,
        device: str = "cpu",
        coco_to_label: Optional[Dict[int, int]] = None,
    ):
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Missing weights: {self.weights_path}")
        self._yolo = YOLO(str(self.weights_path))
        names = self._yolo.names
        if len(names) != 80 or names[COCO_PERSON_INDEX] != "person":
            raise ValueError("Expected a COCO-80 checkpoint whose class 0 is 'person'")
        self.device = device
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)
        self.coco_to_label: Dict[int, int] = dict(PERSON_ONLY if coco_to_label is None else coco_to_label)
        if not self.coco_to_label:
            raise ValueError("coco_to_label must name at least one class")
        for coco_index in self.coco_to_label:
            if coco_index not in COCO_NAMES or names[coco_index] != COCO_NAMES[coco_index]:
                raise ValueError(f"COCO class {coco_index} is not {COCO_NAMES.get(coco_index)!r} in this checkpoint")
        self._classes = sorted(self.coco_to_label)
        # lookup table cls index -> project label (only the requested classes are ever produced)
        self._label_lut = torch.zeros(80, dtype=torch.int64)
        for coco_index, label in self.coco_to_label.items():
            self._label_lut[coco_index] = int(label)

    # --- minimal nn.Module-like surface used by the pipeline helpers -------------
    def eval(self):
        self._yolo.model.eval()
        return self

    def to(self, *_args, **_kwargs):
        return self

    def parameters(self):
        return self._yolo.model.parameters()

    def __call__(self, images: torch.Tensor, _targets=None):
        if images.dim() != 4:
            raise ValueError(f"Expected BCHW input, got {tuple(images.shape)}")
        _, _, height, width = images.shape
        if height % 32 or width % 32:
            raise ValueError(f"Input {(height, width)} is not stride-32 aligned")
        # One memory layout for every input (full frames, crops, packed canvases). Dataset tensors
        # come out of torchvision as channels_last, which the CPU convolutions run ~30% faster on,
        # while crops/canvases/synthetic profile inputs are NCHW-contiguous; without this the ROI
        # methods would be timed on the slow path and full-frame on the fast one.
        images = images.float()
        if not images.is_contiguous(memory_format=torch.channels_last):
            images = images.contiguous(memory_format=torch.channels_last)  # dense copy of views
        images = images.clamp(0.0, 1.0)
        results = self._yolo.predict(
            source=images,
            verbose=False,
            device=self.device,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            classes=self._classes,
        )
        output = []
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                output.append({
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                    "labels": torch.empty((0,), dtype=torch.int64),
                    "scores": torch.empty((0,), dtype=torch.float32),
                })
                continue
            xyxy = boxes.xyxy.float().clone()
            xyxy[:, [0, 2]] /= float(width)
            xyxy[:, [1, 3]] /= float(height)
            output.append({
                "boxes": xyxy,
                "labels": self._label_lut[boxes.cls.long().cpu()],
                "scores": boxes.conf.float(),
            })
        return None, output

    def predict_native(self, image_bgr, long_side: int):
        """Ultralytics' own letterbox pipeline on a BGR numpy image (reference only)."""
        result = self._yolo.predict(
            source=image_bgr,
            imgsz=int(long_side),
            verbose=False,
            device=self.device,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            classes=self._classes,
        )[0]
        return result.boxes.xyxy.float().cpu(), result.boxes.conf.float().cpu()


def model_provenance(
    weights_path: Path = DEFAULT_WEIGHTS, coco_to_label: Optional[Dict[int, int]] = None
) -> Dict[str, Any]:
    """Record exactly which weights and library versions produced a result."""
    import ultralytics

    weights_path = Path(weights_path)
    checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    train_args = checkpoint.get("train_args", {}) or {}
    mapping = dict(PERSON_ONLY if coco_to_label is None else coco_to_label)
    extra: Dict[str, Any] = {}
    if mapping != PERSON_ONLY:  # MOT17 provenance keeps its original keys untouched
        extra["target_classes"] = [
            {"coco_index": index, "project_label": label, "name": COCO_NAMES[index]}
            for index, label in sorted(mapping.items())
        ]
    return {
        **extra,
        "weights_file": weights_path.name,
        "weights_sha256": sha256_file(weights_path),
        "weights_bytes": weights_path.stat().st_size,
        "weights_source_url": WEIGHTS_URL,
        "weights_license": checkpoint.get("license"),
        "weights_training_ultralytics_version": checkpoint.get("version"),
        "weights_training_date": checkpoint.get("date"),
        "weights_training_imgsz": train_args.get("imgsz"),
        "weights_training_data": "COCO (coco.yaml)",
        "num_classes": 80,
        "target_class": {"coco_index": COCO_PERSON_INDEX, "project_label": PERSON_LABEL, "name": "person"},
        "ultralytics_version": ultralytics.__version__,
        "torch_version": str(torch.__version__),
        "evaluation_conf": EVALUATION_CONF,
        "nms_iou": NMS_IOU,
        "max_detections": MAX_DETECTIONS,
        "input_range": "float32 [0, 1], RGB, no mean/std normalization",
    }
