"""Phase 3c: choose the tracker confidence and padding on the CALIBRATION sequences.

Mirrors the original padding selection (``run_pilot.run_padding_sweep``: smallest
padding that keeps >= 95% of full-frame mAP50 with >= 98% ROI coverage), with two
adaptations that are declared here before any result was seen:

1. Coverage is measured on *detectable* GT only: scored GT that the full-frame
   detector itself finds at IoU >= 0.5 on that frame (cache, conf 0.01). ROIs come
   from detections, so GT the full model misses cannot be covered by design; the
   original VID-trained detectors had far higher recall than a COCO model on
   320-px MOT17 frames. Mean fraction of GT box area inside the union of candidate
   ROIs, on frames that are not forced to full-frame fallback.
2. The operational confidence is swept too (grid in ``profiles``), since no frozen
   confidence exists for this detector.

Rule, per operational confidence c: go through the padding grid in ascending order;
a padding is *eligible* when coverage >= 0.98 and NONE/FULL mAP50 ratio >= 0.95
(open loop, all frames incl. fallbacks, every ``--frame-stride``-th frame; the ROI
cache always uses every frame). The first eligible padding of each c is its
candidate. Across confidences choose the candidate with the smallest NONE
tensor-pixel ratio (compute proxy), ties broken by higher NONE mAP50. If nothing is
eligible the config with the highest coverage is selected and ``criterion_met`` is
False. The mAP check is only run for configs that pass the coverage gate.

This module only writes the sweep (``sweep_grid.csv``, ``sweep_summary.json``). The
gate rule is informational; ``selection.json`` (required by the evaluation scope) is
written separately once the operating point(s) are decided.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cpu_pilot import run_pilot  # noqa: E402
from experiments.roi_ablation_ext import caches  # noqa: E402
from experiments.roi_ablation_ext.dataset_spec import SPECS, get_spec  # noqa: E402
from experiments.roi_ablation_ext.detector import DEFAULT_WEIGHTS  # noqa: E402
from experiments.roi_ablation_ext.evaluation import classify_detections  # noqa: E402
from experiments.roi_ablation_ext.open_loop import (  # noqa: E402
    load_cost_coefficients,
    make_dataset,
    run_methods,
    scope_dir,
    warm_detector,
)
from experiments.roi_ablation_ext.profiles import OPERATIONAL_CONF_GRID, Profile, get_profile  # noqa: E402
from dataset.mot17 import read_manifest  # noqa: E402

COVERAGE_GATE = 0.98
MAP_RATIO_GATE = 0.95
MASK_DOWNSCALE = 4  # coverage is measured on a 1/4-resolution mask


def detectable_flags(full_row: Dict[str, Any], gt_rows: Sequence[Sequence[float]]) -> np.ndarray:
    """For each scored GT box: does the full-frame cache detect it at IoU >= 0.5?"""
    real = np.asarray([g[:4] for g in gt_rows if int(g[4]) == 0], dtype=np.float32).reshape(-1, 4)
    detections = full_row["detections"]
    boxes = np.asarray([d["bbox"] for d in detections], dtype=np.float32).reshape(-1, 4)
    scores = np.asarray([d["confidence"] for d in detections], dtype=np.float32)
    _, found = classify_detections(boxes, scores, real, np.zeros(len(real), dtype=np.int64))
    return found


def roi_coverage(rois: Sequence[Sequence[int]], gt_boxes: np.ndarray, frame_hw):
    """(per-GT fraction of box area inside the ROI union, union area fraction); 1/4-res mask."""
    frame_h, frame_w = frame_hw
    scale = MASK_DOWNSCALE
    mask = np.zeros((frame_h // scale + 2, frame_w // scale + 2), dtype=bool)
    for x1, y1, x2, y2 in rois:
        mask[int(y1) // scale:-(-int(y2) // scale), int(x1) // scale:-(-int(x2) // scale)] = True
    fractions = np.zeros(len(gt_boxes), dtype=np.float64)
    for index, (x1, y1, x2, y2) in enumerate(gt_boxes):
        gx1, gy1 = max(0, int(x1)) // scale, max(0, int(y1)) // scale
        gx2, gy2 = -(-min(frame_w, int(np.ceil(x2))) // scale), -(-min(frame_h, int(np.ceil(y2))) // scale)
        region = mask[gy1:max(gy1 + 1, gy2), gx1:max(gx1 + 1, gx2)]
        fractions[index] = float(region.mean()) if region.size else 0.0
    return fractions, float(mask[: frame_h // scale + 1, : frame_w // scale + 1].mean())


def coverage_stats(
    full_rows: Sequence[Dict[str, Any]], roi_rows: Sequence[Dict[str, Any]],
    gt_by_frame: Sequence[Sequence[Sequence[float]]], detectable: Sequence[np.ndarray],
) -> Dict[str, float]:
    detectable_fractions: List[float] = []
    all_fractions: List[float] = []
    area_fractions: List[float] = []
    nonforced = 0
    for full, roi, gt, flags in zip(full_rows, roi_rows, gt_by_frame, detectable):
        if roi["forced_full_frame"]:
            continue
        nonforced += 1
        real = np.asarray([g[:4] for g in gt if int(g[4]) == 0], dtype=np.float32).reshape(-1, 4)
        fractions, area = roi_coverage(roi["candidate_rois_xyxy"], real, full["frame_hw"])
        area_fractions.append(area)
        all_fractions.extend(fractions.tolist())
        detectable_fractions.extend(fractions[flags].tolist())
    return {
        "nonforced_frames": nonforced,
        "forced_fraction": 1.0 - nonforced / max(1, len(roi_rows)),
        "coverage_detectable_gt": float(np.mean(detectable_fractions)) if detectable_fractions else None,
        "coverage_all_gt": float(np.mean(all_fractions)) if all_fractions else None,
        "mean_roi_union_area_fraction": float(np.mean(area_fractions)) if area_fractions else None,
        "detectable_gt_count": len(detectable_fractions),
    }


def run_calibration(profile: Profile, args) -> Dict[str, Any]:
    scope = "calibration"
    cache_dir = scope_dir(args.output_root, profile, scope) / "cache"
    full_rows, full_meta = caches.load_full_cache(cache_dir)
    manifest_rows = [r for r in read_manifest(args.manifest)
                     if r["split"] == scope and r["video_id"] in full_meta["sequences"]]
    if [r["video_id"] + ":" + str(r["frame_index"]) for r in manifest_rows] != [
            r["frame_id"] for r in full_rows]:
        raise ValueError("Manifest and full-detection cache are not frame-aligned")
    gt_by_frame = [r["gt"] for r in manifest_rows]
    detectable = [detectable_flags(f, g) for f, g in zip(full_rows, gt_by_frame)]

    spec = args.spec
    dataset = make_dataset(profile, scope, args.manifest, args.data_root, spec)
    detector = spec.make_detector(args.weights).eval()
    warm_detector(detector, profile)
    coefficients = load_cost_coefficients(profile, spec.cost_dir)

    grid_rows: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    paddings = tuple(int(round(p * profile.long_side / 320)) for p in args.paddings_320) \
        if args.paddings_320 else profile.padding_grid
    for conf in args.conf_grid:
        for padding in paddings:
            roi_rows = caches.derive_roi_rows(full_rows, conf, padding)
            stats = coverage_stats(full_rows, roi_rows, gt_by_frame, detectable)
            row = {"conf": conf, "padding": padding, **stats,
                   "coverage_gate_passed": bool(
                       stats["coverage_detectable_gt"] is not None
                       and stats["coverage_detectable_gt"] >= COVERAGE_GATE),
                   "none_mAP50": None, "full_mAP50": None, "map_ratio": None,
                   "none_pixel_ratio": None, "none_latency_ms": None, "full_latency_ms": None,
                   "eligible": False}
            # every config is measured: the sweep is the evidence for the choice
            out_dir = (scope_dir(args.output_root, profile, scope) / "sweep_runs"
                       / f"{caches.roi_config_name(conf, padding)}_stride{args.frame_stride}")
            result = run_methods(profile, scope, detector, dataset, full_rows, roi_rows,
                                 ("FULL", "NONE"), coefficients, args.frame_stride,
                                 out_dir, verbose=False, spec=spec)
            full = result["methods"]["FULL"]["all"]
            none = result["methods"]["NONE"]["all"]
            row.update({
                "none_mAP50": none["mAP50"], "full_mAP50": full["mAP50"],
                "map_ratio": none["mAP50"] / full["mAP50"] if full["mAP50"] > 0 else None,
                "none_pixel_ratio": none["tensor_pixels_over_full_frame_input"],
                "none_latency_ms": none["latency_mean_ms"],
                "full_latency_ms": full["latency_mean_ms"],
            })
            row["eligible"] = bool(row["coverage_gate_passed"] and row["map_ratio"] is not None
                                   and row["map_ratio"] >= MAP_RATIO_GATE)
            print(f"[{profile.name}] c={conf:.2f} pad={padding:4d} "
                  f"cov={stats['coverage_detectable_gt']:.3f} area={stats['mean_roi_union_area_fraction']:.3f} "
                  f"forced={stats['forced_fraction']:.2f} "
                  f"ratio={row['map_ratio'] if row['map_ratio'] is None else round(row['map_ratio'], 3)} "
                  f"eligible={row['eligible']}", flush=True)
            grid_rows.append(row)

    # First eligible padding per confidence (the original rule), reported for information.
    for conf in args.conf_grid:
        first = next((r for r in grid_rows if r["conf"] == conf and r["eligible"]), None)
        if first is not None:
            candidates.append(first)
    best = (min(candidates, key=lambda r: (r["none_pixel_ratio"], -r["none_mAP50"]))
            if candidates else None)
    selection = {
        "profile": profile.name,
        "status": "SWEEP_ONLY_NO_SELECTION_WRITTEN",
        "gate_rule_result": best,
        "gate_rule_candidates": candidates,
        "coverage_gate": COVERAGE_GATE,
        "map_ratio_gate": MAP_RATIO_GATE,
        "frame_stride_for_map_check": args.frame_stride,
        "gate_rule": __doc__.split("Rule, per operational confidence c:")[1].split("Writes")[0].strip(),
        "calibration_sequences": full_meta["sequences"],
        "calibration_frames": len(full_rows),
        "full_cache_sha256": full_meta["full_detection_cache_sha256"],
        "cost_coefficients": coefficients,
        "git_commit": caches.git_commit(),
    }
    sweep_dir = scope_dir(args.output_root, profile, scope)
    with (sweep_dir / f"sweep_grid{args.tag}.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid_rows[0]))
        writer.writeheader()
        writer.writerows(grid_rows)
    caches.write_json_exclusive(sweep_dir / f"sweep_summary{args.tag}.json", selection)
    print(f"[{profile.name}] gate-rule result (informational): "
          f"{None if best is None else (best['conf'], best['padding'])}", flush=True)
    return selection


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=sorted(SPECS), default="mot17")
    parser.add_argument("--long-side", type=int, nargs="+", default=None,
                        help="default: 320 640 (mot17) or 640 960 1344 (visdrone)")
    parser.add_argument("--conf-grid", type=float, nargs="+", default=list(OPERATIONAL_CONF_GRID))
    parser.add_argument("--paddings-320", type=int, nargs="+", default=None,
                        help="padding subset in 320-px model units (scaled by long_side/320); default: full grid")
    parser.add_argument("--tag", default="", help="suffix for sweep_grid/sweep_summary files, e.g. _lowconf")
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args(argv)
    args.spec = spec = get_spec(args.dataset)
    args.output_root = args.output_root or spec.output_root
    args.manifest = args.manifest or spec.manifest
    args.data_root = args.data_root or spec.data_root
    long_sides = args.long_side or ([320, 640] if args.dataset == "mot17" else [640, 960, 1344])
    run_pilot._configure_runtime()  # once per process (interop threads can only be set once)
    for long_side in long_sides:
        run_calibration(spec.profile(long_side), args)


if __name__ == "__main__":
    main()
