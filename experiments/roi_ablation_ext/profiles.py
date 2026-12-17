"""Experiment profiles for the MOT17 / COCO yolo26n ROI ablation.

One profile per model long side. Everything that the frozen Stage 02 code takes
from ``stage4.MODEL_CONFIGS`` / Stage 3 selections is defined here instead, so no
ImageNet-VID artifact is involved.

PAD canvases keep the original study's scale relative to the full model input
(original: 160/192/256 on a 320x320 input, i.e. 0.25/0.36/0.64 of its area).
For long side 320 the same canvases are used; for 640 they are doubled
(320/384/512). Note that 256 (at 320) and 512 (at 640) are *larger* than a 16:9
full-frame input; the packer may fail on them and fall back, which is recorded.

The tracker padding grid is in model-input pixels, like the original (32..224 at
a 320 input); the 640 grid is twice as large so the grid covers the same physical
fraction of the frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "yolo26n"  # key into run_pilot.ROI_GRID (stride 32); the weights are COCO yolo26n
ROI_GRID = 32
NMS_IOU = 0.45
QUALITY_CONFIDENCE = 0.01  # equals stage4.QUALITY_CONFIDENCE used inside the reused helpers
KEY_FRAME_INTERVAL = 10

# Same sweep values as run_pilot.PADDING_VALUES at 320; doubled at 640.
# Original grid plus small values: the first sweep showed that the original grid (>=32 px)
# already makes the ROI union cover ~50% of a 320-px MOT17 frame because pedestrians are tiny.
PADDING_GRID_320 = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 224)
OPERATIONAL_CONF_GRID = (0.25, 0.4, 0.5)

# PaD-paper variant (arXiv 1809.01701, sec. 4): ROIs are the previous-frame detections above a
# confidence threshold with NO padding before merging; context only comes from the greedy
# expansion of the merged boxes up to the packed-layout slot. Same canvases as PAD-<c>, same
# packer (equal-grid layout, scale 1.0) and same anchor interval as every other method, so the
# only difference to PAD-<c> is the ROI input (padding 0 instead of the tracker padding).
PAD_PAPER_PREFIX = "PADP-"
PAD_PAPER_PADDING = 0


def paper_pad_base_method(method: str):
    """``PADP-160`` -> ``PAD-160`` (the frozen packer's method name); None otherwise."""
    if method.startswith(PAD_PAPER_PREFIX):
        return "PAD-" + method[len(PAD_PAPER_PREFIX):]
    return None


@dataclass(frozen=True)
class Profile:
    long_side: int
    pad_canvases: Tuple[int, ...]
    padding_grid: Tuple[int, ...]
    cost_shapes: Tuple[Tuple[int, int], ...]

    @property
    def name(self) -> str:
        return f"L{self.long_side}"

    @property
    def methods(self) -> Tuple[str, ...]:
        return (
            ("FULL", "NONE", "OVERLAP", "FCG", "CA", "FULL-TECH")
            + tuple(f"PAD-{size}" for size in self.pad_canvases)
            + tuple(f"{PAD_PAPER_PREFIX}{size}" for size in self.pad_canvases)
        )


PROFILES: Dict[int, Profile] = {
    320: Profile(
        long_side=320,
        pad_canvases=(160, 192, 256),
        padding_grid=PADDING_GRID_320,
        cost_shapes=(
            (32, 32), (64, 64), (96, 96), (128, 128), (160, 160), (192, 192), (256, 256),
            (320, 320), (64, 128), (128, 64), (160, 320), (320, 160), (192, 320), (256, 320),
        ),
    ),
    640: Profile(
        long_side=640,
        pad_canvases=(320, 384, 512),
        padding_grid=tuple(value * 2 for value in PADDING_GRID_320),
        cost_shapes=(
            (32, 32), (64, 64), (128, 128), (192, 192), (256, 256), (320, 320), (384, 384),
            (512, 512), (128, 256), (256, 128), (160, 320), (320, 160), (192, 320),
            (256, 320), (352, 640), (480, 640), (256, 640), (128, 640),
        ),
    ),
    # Native resolution: 1920x1080 sequences run at 1920x1088 (1080 -> nearest stride multiple),
    # MOT17-05 (640x480) is never upscaled (see dataset.mot17.native_capped_long_side).
    # Canvases keep the 0.5/0.6/0.8 long-side ratios of the other profiles; paddings are the
    # 320 grid x6, i.e. the same fraction of the frame. All sizes are stride-32 multiples.
    1920: Profile(
        long_side=1920,
        pad_canvases=(960, 1152, 1536),
        padding_grid=tuple(value * 6 for value in PADDING_GRID_320),
        cost_shapes=(
            (128, 128), (256, 256), (384, 384), (512, 512), (640, 640), (768, 768),
            (960, 960), (1152, 1152), (1536, 1536),
            (256, 640), (480, 640), (544, 960), (320, 1920), (640, 1920), (768, 1920),
            (1088, 960), (1088, 1920),
        ),
    ),
}


def _scaled_grid(ratio: float) -> Tuple[int, ...]:
    return tuple(int(round(value * ratio)) for value in PADDING_GRID_320)


# VisDrone-VID: every frame is downsampled to 1344x756 (the smallest size shared by all sequences),
# so the native profile is 1344 (model input 768x1344, 756 -> 768) and 640/960 are 0.476x / 0.714x
# of it (inputs 352x640 and 544x960). Canvases keep the 0.5/0.6/0.8 long-side ratios snapped to
# the stride-32 grid; paddings are the 320 grid scaled by long_side/320 (same fraction of the
# frame as in the other profiles). Cost shapes are the 1920 profile's shape family scaled to each
# long side (squares up to the largest canvas, strips and half frames, the full-frame input).
VISDRONE_PROFILES: Dict[int, Profile] = {
    640: Profile(
        long_side=640,
        pad_canvases=(320, 384, 512),
        padding_grid=_scaled_grid(2.0),
        cost_shapes=PROFILES[640].cost_shapes,  # full input is 352x640 here as for 1920x1080 MOT17
    ),
    960: Profile(
        long_side=960,
        pad_canvases=(480, 576, 768),
        padding_grid=_scaled_grid(3.0),
        cost_shapes=(
            (64, 64), (128, 128), (192, 192), (256, 256), (320, 320), (384, 384), (480, 480),
            (576, 576), (768, 768),
            (128, 320), (224, 320), (288, 480), (160, 960), (320, 960), (384, 960),
            (544, 480), (544, 960),
        ),
    ),
    1344: Profile(
        long_side=1344,
        pad_canvases=(672, 800, 1056),
        padding_grid=_scaled_grid(1344 / 320),
        cost_shapes=(
            (96, 96), (192, 192), (288, 288), (352, 352), (448, 448), (544, 544), (672, 672),
            (800, 800), (1056, 1056),
            (192, 448), (352, 448), (384, 672), (224, 1344), (448, 1344), (544, 1344),
            (768, 672), (768, 1344),
        ),
    ),
}

PROFILE_SETS: Dict[str, Dict[int, Profile]] = {"mot17": PROFILES, "visdrone": VISDRONE_PROFILES}


def get_profile(long_side: int, dataset: str = "mot17") -> Profile:
    profiles = PROFILE_SETS[dataset]
    try:
        return profiles[int(long_side)]
    except KeyError as exc:
        raise ValueError(
            f"No {dataset} profile for long side {long_side}; choose from {sorted(profiles)}") from exc


def validate_profiles() -> None:
    for profile in [*PROFILES.values(), *VISDRONE_PROFILES.values()]:
        for height, width in profile.cost_shapes:
            if height % ROI_GRID or width % ROI_GRID:
                raise ValueError(f"{profile.name}: shape {(height, width)} is not stride-32 aligned")
        for canvas in profile.pad_canvases:
            if canvas % ROI_GRID:
                raise ValueError(f"{profile.name}: PAD canvas {canvas} is not stride-32 aligned")
            if (canvas, canvas) not in profile.cost_shapes:
                raise ValueError(f"{profile.name}: PAD-{canvas} canvas is missing from the cost shapes")


validate_profiles()
