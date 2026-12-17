"""Phase 3a: CPU cost profile T(H, W) = K + c * H * W for the COCO yolo26n detector.

The cost-aware merger (CA / FULL-TECH) needs a predicted forward latency per crop
shape. This forks ``run_pilot._profile_cost`` because that one is hard-wired to
``CALIBRATION_SHAPES`` (max 320x320) and to a model-forward observer. Here the
shape set comes from the profile (including 640 and rectangular shapes), the fit
is the same affine least squares on per-shape medians, and the actual tensor
shape reaching the network is verified with a forward pre-hook.

Content: a real calibration frame (MOT17-09 first frame) resized to each shape,
so detector post-processing sees realistic activations. No evaluation sequence is
read. Output (immutable): ``<output>/cost_profile_L<long_side>.json`` + raw CSV.

    python -m experiments.roi_ablation_ext.cost_profile --long-side 320 640
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.mot17 import Mot17Dataset  # noqa: E402
from experiments.cpu_pilot import run_pilot  # noqa: E402
from experiments.roi_ablation_ext.dataset_spec import SPECS, get_spec  # noqa: E402
from experiments.roi_ablation_ext.detector import (  # noqa: E402
    DEFAULT_WEIGHTS,
    CocoPersonDetector,
    model_provenance,
)
from experiments.roi_ablation_ext.profiles import Profile, get_profile  # noqa: E402
from tools.helpers.pipeline import run_model_inference  # noqa: E402

DEFAULT_MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "manifest" / "frames.jsonl"
DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "03_calibration" / "cost"
# Sample frame resized to every profiled shape: first frame of one calibration sequence.
SAMPLE_SEQUENCE = {"mot17": "MOT17-09", "visdrone": "uav0000182_00000_v"}
WARMUP_PER_SHAPE = 3


def fit_affine(areas: np.ndarray, times_ms: np.ndarray) -> Dict[str, float]:
    matrix = np.column_stack((np.ones_like(areas), areas))
    intercept, slope = np.linalg.lstsq(matrix, times_ms, rcond=None)[0]
    predicted = matrix @ np.asarray([intercept, slope])
    residual = times_ms - predicted
    ss_total = float(np.sum((times_ms - times_ms.mean()) ** 2))
    return {
        "K_ms": float(intercept),
        "c_ms_per_pixel": float(slope),
        "tau_pixels": float(intercept / slope) if slope > 0 else None,
        "r_squared": 1.0 - float(np.sum(residual ** 2)) / ss_total if ss_total > 0 else 1.0,
        "mae_ms": float(np.mean(np.abs(residual))),
        "rmse_ms": float(np.sqrt(np.mean(residual ** 2))),
        "max_abs_residual_ms": float(np.max(np.abs(residual))),
    }


def profile_cost(
    detector: CocoPersonDetector,
    sample: torch.Tensor,
    shapes: Sequence[Sequence[int]],
    repetitions: int,
) -> Dict[str, Any]:
    seen: List[tuple] = []
    network = detector._yolo.model
    hook = network.register_forward_pre_hook(
        lambda _module, inputs: seen.append(tuple(int(v) for v in inputs[0].shape[-2:]))
    )
    rows: List[Dict[str, Any]] = []
    per_shape: Dict[tuple, List[float]] = {}
    try:
        with torch.inference_mode():
            for index, (height, width) in enumerate(shapes, 1):
                batch = F.interpolate(sample, size=(height, width), mode="bilinear",
                                      align_corners=False)
                for _ in range(WARMUP_PER_SHAPE):
                    run_model_inference(detector, batch)
                for repetition in range(repetitions):
                    before = len(seen)
                    start = time.perf_counter()
                    run_model_inference(detector, batch)
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    if len(seen) != before + 1 or seen[-1] != (height, width):
                        raise RuntimeError(
                            f"Shape {(height, width)} did not reach the network exactly once: "
                            f"{seen[before:]}"
                        )
                    per_shape.setdefault((height, width), []).append(elapsed_ms)
                    rows.append({"height": height, "width": width,
                                 "repetition": repetition, "latency_ms": elapsed_ms})
                print(f"  shape {index}/{len(shapes)} {(height, width)}: "
                      f"median {np.median(per_shape[(height, width)]):.1f} ms", flush=True)
    finally:
        hook.remove()
    shape_rows = [
        {"height": h, "width": w, "area": h * w,
         "median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)),
         "min_ms": float(np.min(v)), "max_ms": float(np.max(v))}
        for (h, w), v in sorted(per_shape.items(), key=lambda item: item[0][0] * item[0][1])
    ]
    areas = np.asarray([row["area"] for row in shape_rows], dtype=np.float64)
    medians = np.asarray([row["median_ms"] for row in shape_rows], dtype=np.float64)
    fit = fit_affine(areas, medians)
    for row in shape_rows:
        row["predicted_ms"] = fit["K_ms"] + fit["c_ms_per_pixel"] * row["area"]
        row["residual_ms"] = row["median_ms"] - row["predicted_ms"]
    if not (math.isfinite(fit["K_ms"]) and math.isfinite(fit["c_ms_per_pixel"])
            and fit["K_ms"] > 0 and fit["c_ms_per_pixel"] > 0):
        raise ValueError(f"Nonphysical affine fit: {fit}")
    return {"fit": fit, "shapes": shape_rows, "raw": rows}


def validate_fit(
    detector: CocoPersonDetector,
    sample: torch.Tensor,
    shapes: Sequence[Sequence[int]],
    fit: Dict[str, float],
    repetitions: int = 7,
    seed: int = 0,
) -> Dict[str, Any]:
    """Re-time every shape in a shuffled order and compare with the affine prediction.

    The first profile of this study was taken while the machine was busy and over-predicted
    large shapes by up to 50%; this check makes such drift visible instead of silent.
    """
    order = list(shapes)
    np.random.default_rng(seed).shuffle(order)
    rows = []
    with torch.inference_mode():
        for height, width in order:
            batch = F.interpolate(sample, size=(height, width), mode="bilinear",
                                  align_corners=False)
            run_model_inference(detector, batch)
            times = []
            for _ in range(repetitions):
                start = time.perf_counter()
                run_model_inference(detector, batch)
                times.append((time.perf_counter() - start) * 1000.0)
            measured = float(np.median(times))
            predicted = fit["K_ms"] + fit["c_ms_per_pixel"] * height * width
            rows.append({"height": height, "width": width, "measured_ms": measured,
                         "predicted_ms": predicted, "relative_error": predicted / measured - 1.0})
    errors = np.asarray([row["relative_error"] for row in rows])
    largest = max(rows, key=lambda row: row["height"] * row["width"])
    return {"order_seed": seed, "repetitions": repetitions, "rows": rows,
            "mean_abs_relative_error": float(np.mean(np.abs(errors))),
            "max_abs_relative_error": float(np.max(np.abs(errors))),
            "largest_shape_relative_error": largest["relative_error"]}


def run(profile: Profile, args) -> Path:
    spec = args.spec
    sample_sequence = SAMPLE_SEQUENCE[spec.name]
    dataset = spec.dataset_cls(args.manifest, args.data_root, profile.long_side,
                               splits=["calibration"], sequences=[sample_sequence])
    sample = dataset[0][0].unsqueeze(0).float()
    detector = spec.make_detector(args.weights).eval()
    print(f"[{profile.name}] profiling {len(profile.cost_shapes)} shapes x "
          f"{args.repetitions} reps", flush=True)
    result = profile_cost(detector, sample, profile.cost_shapes, args.repetitions)
    validation = validate_fit(detector, sample, profile.cost_shapes, result["fit"])
    print(f"[{profile.name}] validation (shuffled re-timing): mean |err| "
          f"{validation['mean_abs_relative_error']:.1%}, max {validation['max_abs_relative_error']:.1%}, "
          f"largest shape {validation['largest_shape_relative_error']:+.1%}", flush=True)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"cost_profile_{profile.name}.json"
    raw_path = out_dir / f"cost_raw_{profile.name}.csv"
    document = {
        "profile": profile.name,
        "long_side": profile.long_side,
        "model": model_provenance(args.weights, spec.coco_to_label),
        "dataset": spec.name,
        "runtime": run_pilot._runtime_environment(),
        "fit": result["fit"],
        "validation": validation,
        "shapes": result["shapes"],
        "warmup_per_shape": WARMUP_PER_SHAPE,
        "repetitions_per_shape": args.repetitions,
        "timing_mode": "inference_only_at_evaluation_conf",
        "timing_boundary": "detector forward including Ultralytics post-processing (conf 0.01)",
        "sample_frame": f"{sample_sequence} first frame resized to each shape (bilinear)",
        "python": platform.python_version(),
        "note": "T(H,W) = K_ms + c_ms_per_pixel * H * W; consumed by AffineCostMerger.",
    }
    with target.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2)
    with raw_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["height", "width", "repetition", "latency_ms"])
        writer.writeheader()
        writer.writerows(result["raw"])
    fit = result["fit"]
    print(f"[{profile.name}] K={fit['K_ms']:.2f} ms  c={fit['c_ms_per_pixel']:.3e} ms/px  "
          f"tau={fit['tau_pixels']:.0f} px  R2={fit['r_squared']:.4f}  "
          f"MAE={fit['mae_ms']:.2f} ms  max|res|={fit['max_abs_residual_ms']:.2f} ms", flush=True)
    return target


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=sorted(SPECS), default="mot17")
    parser.add_argument("--long-side", type=int, nargs="+", default=None,
                        help="default: 320 640 (mot17) or 640 960 1344 (visdrone)")
    parser.add_argument("--repetitions", type=int, default=15)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    args.spec = spec = get_spec(args.dataset)
    args.manifest = args.manifest or spec.manifest
    args.data_root = args.data_root or spec.data_root
    args.output_dir = args.output_dir or spec.cost_dir
    long_sides = args.long_side or ([320, 640] if args.dataset == "mot17" else [640, 960, 1344])
    run_pilot._configure_runtime()  # once per process (interop threads can only be set once)
    for long_side in long_sides:
        run(spec.profile(long_side), args)


if __name__ == "__main__":
    main()
