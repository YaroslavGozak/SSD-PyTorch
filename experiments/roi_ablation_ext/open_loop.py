"""Phase 3b: open-loop ROI-merger ablation (Stage-02 style) on MOT17 or VisDrone-VID.

The dataset is chosen with ``--dataset {mot17,visdrone}`` (default mot17; see dataset_spec.py).

Reuses ``stage02_runner._process_method`` (all ROI-merger logic and fallbacks)
unchanged, and replaces everything dataset/model specific:
  * data           Mot17Dataset (stretch preprocessing, [0,1] tensors)
  * detector       CocoPersonDetector (person-only, clamps input to [0,1])
  * caches         caches.py (full detections once, ROI caches per conf/padding)
  * evaluation     evaluation.evaluate_with_ignores (real GT first, ignore regions
                   only discard unmatched detections), coverage on scored GT only
  * cost model     fit from cost_profile.py

Subcommands (run in this order):
  build-full   full-frame detector cache for a scope (calibration | evaluation)
  derive-roi   tracker ROI cache for one (operational conf, padding)
  run          evaluate methods against a ROI cache
Evaluation scope refuses to run without a ``selection.json`` (``write-selection``, frozen
after calibration) and only accepts its confidence and operating-point paddings.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.mot17 import (  # noqa: E402
    CALIBRATION_SEQUENCES,
    EVALUATION_SEQUENCES,
    Mot17Dataset,
)
from experiments.roi_ablation_ext.dataset_spec import SPECS, DatasetSpec, get_spec  # noqa: E402
from experiments.cpu_pilot import run_pilot  # noqa: E402
from experiments.roi_ablation import stage02_runner as stage02  # noqa: E402
from experiments.roi_ablation_ext import caches  # noqa: E402
from experiments.roi_ablation_ext.detector import DEFAULT_WEIGHTS, CocoPersonDetector  # noqa: E402
from experiments.roi_ablation_ext.evaluation import evaluate_with_ignores  # noqa: E402
from experiments.roi_ablation_ext import fast_merger  # noqa: E402
from experiments.roi_ablation_ext.profiles import (  # noqa: E402
    MODEL_NAME,
    PAD_PAPER_PADDING,
    PROFILES,
    Profile,
    get_profile,
    paper_pad_base_method,
)
from tools.benchmarks.video_artifacts import clean  # noqa: E402

DEFAULT_MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "mot17" / "manifest" / "frames.jsonl"
DEFAULT_DATA_ROOT = Path(os.environ.get("MOT17_ROOT", r"E:\Datasets\MOT17\train"))
DEFAULT_OUTPUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17"
COST_DIR = DEFAULT_OUTPUT / "03_calibration" / "cost"
SCOPES = {"calibration": CALIBRATION_SEQUENCES, "evaluation": EVALUATION_SEQUENCES}  # MOT17 (compat)
MOT17_SPEC = get_spec("mot17")


def scope_dir(output_root: Path, profile: Profile, scope: str) -> Path:
    return Path(output_root) / profile.name / scope


def load_cost_coefficients(profile: Profile, cost_dir: Path = COST_DIR) -> Dict[str, float]:
    path = Path(cost_dir) / f"cost_profile_{profile.name}.json"
    fit = json.loads(path.read_text(encoding="utf-8"))["fit"]
    return {"K_ms": float(fit["K_ms"]), "c_ms_per_pixel": float(fit["c_ms_per_pixel"])}


def warm_detector(detector: CocoPersonDetector, profile: Profile, repetitions: int = 2) -> None:
    """Untimed warm-up on every profiled shape, as the frozen runner does."""
    from tools.helpers.pipeline import run_model_inference

    with torch.inference_mode():
        for height, width in profile.cost_shapes:
            batch = torch.zeros((1, 3, height, width), dtype=torch.float32)
            for _ in range(repetitions):
                run_model_inference(detector, batch)


def make_dataset(profile: Profile, scope: str, manifest: Path, data_root: Path,
                 spec: Optional[DatasetSpec] = None) -> Mot17Dataset:
    return (spec or MOT17_SPEC).make_dataset(profile, scope, manifest, data_root)


def frame_gt(targets: Dict[str, Any], spec: Optional[DatasetSpec] = None,
             idx2label: Optional[Dict[int, str]] = None):
    """Pixel-space GT split: (all_gt, difficult, real_only) in compute_map formats."""
    return (spec or MOT17_SPEC).frame_gt(targets, idx2label)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def summarize(rows: List[Dict[str, Any]], preds, gts, diffs, full_areas,
              per_class: bool = False) -> Dict[str, Any]:
    if not rows:
        return {"num_frames": 0}
    totals = [float(r["total_latency_s"]) for r in rows]
    gt_total = sum(int(r["gt_count"]) for r in rows)
    covered = sum(int(r["gt_fully_covered_by_one_segment"]) for r in rows)
    covered90 = sum(int(r["gt_covered_at_least_90_percent_by_one_segment"]) for r in rows)
    out = {
        **evaluate_with_ignores(preds, gts, diffs, per_class=per_class),
        "num_frames": len(rows),
        "total_time_s": sum(totals),
        "FPS_total": len(rows) / sum(totals) if sum(totals) > 0 else None,
        "latency_mean_ms": float(np.mean(totals) * 1000),
        "latency_median_ms": float(np.median(totals) * 1000),
        "latency_p95_ms": float(np.percentile(totals, 95) * 1000),
        "detector_calls": sum(int(r["detector_calls"]) for r in rows),
        "executed_network_forwards": sum(int(r["executed_network_forwards"]) for r in rows),
        "mean_candidate_rois": float(np.mean([r["candidate_roi_count"] for r in rows])),
        "mean_method_segments": float(np.mean([r["method_segment_count"] for r in rows])),
        "tensor_pixels_over_full_frame_input": (
            sum(int(r["tensor_pixels"]) for r in rows) / sum(full_areas) if sum(full_areas) else None
        ),
        "gt_full_coverage": covered / gt_total if gt_total else None,
        "gt_90_percent_coverage": covered90 / gt_total if gt_total else None,
        "fallback_reasons": dict(Counter(r["fallback_reason"] for r in rows if r["fallback_reason"])),
        "mean_detection_count": float(np.mean([len(r["detections"]) for r in rows])),
    }
    for key in ("roi_formation_s", "packing_s", "preprocessing_s", "inference_s", "postprocess_s"):
        out[key] = sum(float(r[key]) for r in rows)
    return out


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run_methods(
    profile: Profile,
    scope: str,
    detector: CocoPersonDetector,
    dataset: Mot17Dataset,
    full_rows: List[Dict[str, Any]],
    roi_rows: List[Dict[str, Any]],
    methods: Sequence[str],
    coefficients: Dict[str, float],
    frame_stride: int = 1,
    out_dir: Optional[Path] = None,
    verbose: bool = True,
    paper_roi_rows: Optional[List[Dict[str, Any]]] = None,
    spec: Optional[DatasetSpec] = None,
) -> Dict[str, Any]:
    """``paper_roi_rows``: unpadded ROI rows (same conf, padding 0) used only by PADP-* methods."""
    spec = spec or MOT17_SPEC
    if len(dataset) != len(full_rows):
        raise ValueError("Dataset and full-detection cache differ in length")
    if any(paper_pad_base_method(m) for m in methods):
        if paper_roi_rows is None or len(paper_roi_rows) != len(full_rows):
            raise ValueError("PADP-* methods need aligned paper_roi_rows (padding 0)")
    position_in_video: Dict[str, int] = {}
    selected: List[int] = []
    for index, row in enumerate(full_rows):
        if dataset.images_info[index]["video_id"] != row["video_id"] or int(
            dataset.images_info[index]["frame_index"]
        ) != int(row["frame_index"]):
            raise ValueError(f"Dataset/cache misalignment at {row['frame_id']}")
        position = position_in_video.get(row["video_id"], 0)
        position_in_video[row["video_id"]] = position + 1
        if position % frame_stride == 0:
            selected.append(index)

    streams = {}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=False)
        for method in methods:
            streams[method] = (out_dir / f"{method.lower().replace('-', '_')}_frames.jsonl").open(
                "x", encoding="utf-8")
    per_method = {m: {"rows": [], "preds": []} for m in methods}
    gts, diffs, camera, video = [], [], [], []
    nonforced, full_areas = [], []
    started = time.perf_counter()
    try:
        # CA / FULL-TECH always use the fast decision path (fast_merger.py); other methods are unaffected.
        with torch.inference_mode(), fast_merger.fast_ca_decision():
            for count, index in enumerate(selected, 1):
                tensor, targets, _ = dataset[index]
                info = dataset.images_info[index]
                full_row, roi_row = full_rows[index], roi_rows[index]
                frame_hw = tuple(int(v) for v in full_row["frame_hw"])
                image_tensor = tensor.unsqueeze(0).float()
                gt_all, diff, gt_real = spec.frame_gt(targets, dataset.idx2label)
                gts.append(gt_all)
                diffs.append(diff)
                camera.append(info["camera"])
                video.append(info["video_id"])
                nonforced.append(not roi_row["forced_full_frame"])
                full_areas.append(int(image_tensor.shape[-2] * image_tensor.shape[-1]))
                for method in methods:
                    tic = time.perf_counter()
                    base_method = paper_pad_base_method(method)
                    method_roi_row = paper_roi_rows[index] if base_method else roi_row
                    result = stage02._process_method(
                        base_method or method, detector, dataset.idx2label, image_tensor,
                        full_row, method_roi_row, coefficients, stage02.NMS_IOU,
                        model_name=MODEL_NAME,
                    )
                    coverage = stage02._gt_coverage(gt_real, result["segments_used_xyxy"], frame_hw)
                    component = (result["roi_formation_s"] + result["packing_s"]
                                 + result["preprocessing_s"] + result["inference_s"]
                                 + result["postprocess_s"])
                    elapsed = max(component, time.perf_counter() - tic)
                    tensor_pixels = int(result["tensor_pixels"])
                    record = {
                        "frame_order_index": full_row["frame_order_index"],
                        "frame_id": full_row["frame_id"],
                        "video_id": full_row["video_id"],
                        "frame_index": full_row["frame_index"],
                        "camera": info["camera"],
                        "method": method,
                        "roi_input_hash": method_roi_row["roi_input_hash"],
                        "roi_input": "paper_padding0" if base_method else "tracker_padded",
                        "forced_full_frame": method_roi_row["forced_full_frame"],
                        "common_forced_fallback_reason": method_roi_row["forced_fallback_reason"],
                        "fallback_reason": result["fallback_reason"],
                        "candidate_roi_count": result["candidate_roi_count"],
                        "method_segment_count": result["method_segment_count"],
                        "segments_used_xyxy": result["segments_used_xyxy"],
                        "method_segments_xyxy": result["method_segments_xyxy"],
                        "detections": result["detections"],
                        "detector_calls": result["detector_calls"],
                        "executed_network_forwards": result["executed_network_forwards"],
                        "tensor_shapes_hw": result["tensor_shapes_hw"],
                        "tensor_pixels": tensor_pixels,
                        "tensor_pixels_over_full_frame_input": tensor_pixels / full_areas[-1],
                        "gt_count": coverage["gt_count"],
                        "gt_fully_covered_by_one_segment": coverage["fully_covered"],
                        "gt_covered_at_least_90_percent_by_one_segment": coverage["covered_90_percent"],
                        "roi_formation_s": result["roi_formation_s"],
                        "packing_s": result["packing_s"],
                        "preprocessing_s": result["preprocessing_s"],
                        "inference_s": result["inference_s"],
                        "postprocess_s": result["postprocess_s"],
                        "total_latency_s": elapsed,
                        "packed_rejected_count": result["packed_rejected_count"],
                        "packing": result.get("packing"),
                        "cost_candidate_evaluations": len(result["cost_decisions"]),
                        "positive_cost_candidate_evaluations": sum(
                            bool(d["merged"]) for d in result["cost_decisions"]),
                        "segment_cost_ms": result.get("segment_cost_ms"),
                    }
                    per_method[method]["rows"].append(record)
                    per_method[method]["preds"].append(stage02._map_predictions(result["detections"]))
                    if streams:
                        streams[method].write(json.dumps(clean(record), allow_nan=False) + "\n")
                if verbose and (count % 50 == 0 or count == len(selected)):
                    print(f"[{profile.name}/{scope}] {count}/{len(selected)} frames "
                          f"({time.perf_counter() - started:.0f}s)", flush=True)
    finally:
        for stream in streams.values():
            stream.close()

    # Within each ROI-input family (tracker-padded vs paper padding-0) every method must have
    # seen the same ROI input on every frame.
    for index in range(len(selected)):
        families: Dict[str, set] = {}
        for m in methods:
            row = per_method[m]["rows"][index]
            families.setdefault(row["roi_input"], set()).add(row["roi_input_hash"])
        if any(len(hashes) != 1 for hashes in families.values()):
            raise RuntimeError("Methods received different shared ROI inputs")

    slices: Dict[str, List[int]] = {
        "all": list(range(len(selected))),
        "non_forced_roi": [i for i, ok in enumerate(nonforced) if ok],
    }
    for name in sorted(set(video)):
        slices[f"seq:{name}"] = [i for i, v in enumerate(video) if v == name]
    for name in sorted(set(camera)):
        slices[f"camera:{name}"] = [i for i, c in enumerate(camera) if c == name]
    summary = {}
    for method in methods:
        summary[method] = {}
        for name, idx in slices.items():
            summary[method][name] = summarize(
                [per_method[method]["rows"][i] for i in idx],
                [per_method[method]["preds"][i] for i in idx],
                [gts[i] for i in idx], [diffs[i] for i in idx],
                [full_areas[i] for i in idx],
                per_class=spec.per_class_metrics,
            )
    result = {"methods": summary, "frames": len(selected), "frame_stride": frame_stride,
              "ca_implementation": fast_merger.IMPLEMENTATION}
    if out_dir is not None:
        caches.write_json_exclusive(out_dir / "summary.json", result)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_selection(root: Path, profile: Profile) -> Dict[str, Any]:
    path = Path(root) / profile.name / "selection.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing calibration selection {path}; the evaluation scope may only use "
            f"parameters chosen on the calibration sequences")
    selection = json.loads(path.read_text(encoding="utf-8"))
    if "operating_points" not in selection or "operational_conf" not in selection:
        raise ValueError(f"{path} must contain operational_conf and operating_points")
    return selection


def write_selection(
    root: Path, profile: Profile, conf: float, paddings: Sequence[int], notes: str,
    evidence: Sequence[str],
) -> Path:
    """Freeze the calibration-chosen operating points (immutable) for the evaluation scope."""
    if not paddings:
        raise ValueError("At least one operating point is required")
    path = Path(root) / profile.name / "selection.json"
    caches.write_json_exclusive(path, {
        "profile": profile.name,
        "operational_conf": float(conf),
        "operating_points": [int(p) for p in sorted(set(paddings))],
        "padding_unit": "model-input pixels",
        "notes": notes,
        "calibration_evidence": list(evidence),
        "git_commit": caches.git_commit(),
    })
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    selection_parser = sub.add_parser("write-selection")
    selection_parser.add_argument("--dataset", choices=sorted(SPECS), default="mot17")
    selection_parser.add_argument("--long-side", type=int, required=True)
    selection_parser.add_argument("--output-root", type=Path, default=None)
    selection_parser.add_argument("--conf", type=float, required=True)
    selection_parser.add_argument("--paddings", type=int, nargs="+", required=True)
    selection_parser.add_argument("--notes", required=True)
    selection_parser.add_argument("--evidence", nargs="*", default=[])
    for name in ("build-full", "derive-roi", "run"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=sorted(SPECS), default="mot17")
        p.add_argument("--long-side", type=int, required=True)
        p.add_argument("--scope", choices=tuple(SCOPES), required=True)
        p.add_argument("--output-root", type=Path, default=None, help="default: the dataset's output root")
        p.add_argument("--manifest", type=Path, default=None)
        p.add_argument("--data-root", type=Path, default=None)
        p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
        if name in ("derive-roi", "run"):
            p.add_argument("--conf", type=float, help="operational confidence (calibration only)")
            p.add_argument("--padding", type=int, help="tracker padding (calibration only)")
        if name == "run":
            p.add_argument("--methods", nargs="+", help="default: all methods of the profile")
            p.add_argument("--frame-stride", type=int, default=1)
            p.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)
    spec = get_spec(args.dataset)
    profile = spec.profile(args.long_side)
    args.output_root = args.output_root or spec.output_root
    if args.command != "write-selection":
        args.manifest = args.manifest or spec.manifest
        args.data_root = args.data_root or spec.data_root
    if args.command == "write-selection":
        print(write_selection(args.output_root, profile, args.conf, args.paddings, args.notes,
                              args.evidence))
        return
    cache_dir = scope_dir(args.output_root, profile, args.scope) / "cache"

    if args.command == "build-full":
        run_pilot._configure_runtime()
        dataset = make_dataset(profile, args.scope, args.manifest, args.data_root, spec)
        detector = spec.make_detector(args.weights).eval()
        caches.build_full_cache(profile, dataset, detector, cache_dir, args.scope,
                                args.weights, args.manifest)
        return

    full_rows, full_meta = caches.load_full_cache(cache_dir)
    conf, padding = args.conf, args.padding
    if args.scope == "evaluation":
        selection = _load_selection(args.output_root, profile)
        conf = selection["operational_conf"] if conf is None else conf
        if conf != selection["operational_conf"] or padding not in selection["operating_points"]:
            raise SystemExit(
                f"Evaluation must use calibration-selected parameters: conf "
                f"{selection['operational_conf']}, padding in {selection['operating_points']}")
    if conf is None or padding is None:
        raise SystemExit("--conf and --padding are required for the calibration scope")

    if args.command == "derive-roi":
        path = caches.write_roi_cache(cache_dir, full_meta, full_rows, conf, padding)
        print(f"ROI cache: {path}")
        return

    roi_dir = cache_dir / caches.roi_config_name(conf, padding)
    roi_rows, roi_meta = caches.load_roi_cache(roi_dir, full_rows, full_meta)
    run_pilot._configure_runtime()
    dataset = make_dataset(profile, args.scope, args.manifest, args.data_root, spec)
    detector = spec.make_detector(args.weights).eval()
    methods = tuple(args.methods) if args.methods else profile.methods
    unknown = set(methods) - set(profile.methods)
    if unknown:
        raise SystemExit(f"Unknown methods for {profile.name}: {sorted(unknown)}")
    warm_detector(detector, profile)
    paper_rows = None
    if any(paper_pad_base_method(m) for m in methods):
        paper_dir = cache_dir / caches.roi_config_name(conf, PAD_PAPER_PADDING)
        if not (paper_dir / "tracker_rois.jsonl").exists():
            caches.write_roi_cache(cache_dir, full_meta, full_rows, conf, PAD_PAPER_PADDING)
        paper_rows, _ = caches.load_roi_cache(paper_dir, full_rows, full_meta)
    run_name = args.run_name or f"{roi_dir.name}_stride{args.frame_stride}"
    out_dir = scope_dir(args.output_root, profile, args.scope) / "runs" / run_name
    result = run_methods(profile, args.scope, detector, dataset, full_rows, roi_rows, methods,
                         load_cost_coefficients(profile, spec.cost_dir), args.frame_stride, out_dir,
                         paper_roi_rows=paper_rows, spec=spec)
    for method in methods:
        row = result["methods"][method]["all"]
        print(f"{method:10s} mAP50={row['mAP50']:.4f} mAP50:95={row['mAP50_95']:.4f} "
              f"recall50={row['recall50']:.4f} lat={row['latency_mean_ms']:.1f}ms "
              f"px/full={row['tensor_pixels_over_full_frame_input']:.2f}")


if __name__ == "__main__":
    main()
