"""Estimate what a faster CA / FULL-TECH decision would do to recorded end-to-end latency.

For every recorded evaluation frame where the merger ran (``roi_formation_s`` > 0) the cached
tracker ROIs are replayed through the fast merger (closed-form effective shape + incremental
selection). The segments are asserted identical to the recorded ones, so inference, pre/post
processing, detections and mAP are unchanged; only the decision time is swapped:
    estimated_total = recorded_total - recorded_formation + fast_formation
(FULL-TECH's fast formation also prices its segments, as the reference does). This is an ESTIMATE
built from recorded measurements plus a replay timing, not a new end-to-end run.
Read-only on all caches/runs; writes one CSV (exclusive).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cpu_pilot import run_pilot  # noqa: E402
from experiments.roi_ablation import stage02_runner as stage02  # noqa: E402
from experiments.roi_ablation_ext import caches  # noqa: E402
from experiments.roi_ablation_ext.dataset_spec import get_spec  # noqa: E402
from experiments.roi_ablation_ext.fast_shape import fast_effective_shape  # noqa: E402
from experiments.roi_ablation_ext.open_loop import load_cost_coefficients  # noqa: E402

GRID = 32
REPS = 2


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fast_formation(method: str, full_row: dict, roi_row: dict, coefficients: Dict[str, float]):
    frame_h, frame_w = map(int, full_row["frame_hw"])
    tensor_h, tensor_w = map(int, full_row["model_input_hw"])
    candidates = [list(map(int, roi)) for roi in roi_row["candidate_rois_xyxy"]]
    best, segments = None, None
    for _ in range(REPS):
        start = time.perf_counter()
        rois = stage02._convert_rois_between_spaces(candidates, (frame_w, frame_h), (tensor_w, tensor_h))
        shape = fast_effective_shape((tensor_h, tensor_w), (frame_h, frame_w), GRID)
        merged = run_pilot.AffineCostMerger(coefficients, record_decisions=False)(rois, effective_shape=shape)
        if method == "FULL-TECH":
            sum(run_pilot._cost_ms(shape(box), coefficients) for box in merged)
            run_pilot._cost_ms((tensor_h, tensor_w), coefficients)
        elapsed = time.perf_counter() - start
        if best is None or elapsed < best:
            best, segments = elapsed, merged
    return best, segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="mot17")
    parser.add_argument("--scope", default="evaluation")
    parser.add_argument("--conf", default="0.10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = get_spec(args.dataset)
    rows_out = []
    for profile in spec.profiles.values():
        run_root = spec.output_root / profile.name / args.scope
        selection_path = spec.output_root / profile.name / "selection.json"
        if not selection_path.is_file():
            continue
        paddings = json.loads(selection_path.read_text(encoding="utf-8"))["operating_points"]
        coefficients = load_cost_coefficients(profile, spec.cost_dir)
        cache = run_root / "cache"
        full_rows, full_meta = caches.load_full_cache(cache)
        by_id = {row["frame_id"]: row for row in full_rows}
        for padding in paddings:
            run_dir = run_root / "runs" / f"eval_c{args.conf}_p{padding}_stride2"
            roi_rows, _ = caches.load_roi_cache(cache / caches.roi_config_name(float(args.conf), padding),
                                                full_rows, full_meta)
            roi_by_id = {full["frame_id"]: roi for full, roi in zip(full_rows, roi_rows)}
            full_total = np.array([r["total_latency_s"] for r in read_jsonl(run_dir / "full_frames.jsonl")])
            for method in ("CA", "FULL-TECH"):
                frames = read_jsonl(run_dir / f"{method.lower().replace('-', '_')}_frames.jsonl")
                est, mismatches, ran = [], 0, 0
                form_ref, form_fast = [], []
                for row in frames:
                    total, formation = float(row["total_latency_s"]), float(row["roi_formation_s"])
                    if formation > 0:
                        elapsed, segments = fast_formation(method, by_id[row["frame_id"]],
                                                           roi_by_id[row["frame_id"]], coefficients)
                        ran += 1
                        recorded = row["method_segments_xyxy"]
                        if row["fallback_reason"] == "" and not row["method_segments_xyxy"] == []:
                            frame_h, frame_w = map(int, by_id[row["frame_id"]]["frame_hw"])
                            tensor_h, tensor_w = map(int, by_id[row["frame_id"]]["model_input_hw"])
                            ref_model = stage02._convert_rois_between_spaces(
                                row["method_segments_xyxy"], (frame_w, frame_h), (tensor_w, tensor_h))
                            mismatches += int(len(ref_model) != len(segments))
                        form_ref.append(formation), form_fast.append(elapsed)
                        total = total - formation + elapsed
                    est.append(total)
                est = np.array(est)
                rec = np.array([r["total_latency_s"] for r in frames])
                rows_out.append({
                    "profile": profile.name, "padding": padding, "method": method,
                    "frames": len(frames), "merger_frames": ran,
                    "full_ms": full_total.mean() * 1000,
                    "recorded_ms": rec.mean() * 1000, "estimated_ms": est.mean() * 1000,
                    "recorded_speed_vs_full": full_total.mean() / rec.mean(),
                    "estimated_speed_vs_full": full_total.mean() / est.mean(),
                    "recorded_formation_ms": np.mean(form_ref) * 1000 if form_ref else 0.0,
                    "fast_formation_ms": np.mean(form_fast) * 1000 if form_fast else 0.0,
                    "segment_count_mismatch_frames": mismatches,
                })
                r = rows_out[-1]
                print(f"{profile.name} p{padding:<3d} {method:9s} full {r['full_ms']:6.1f} | recorded {r['recorded_ms']:6.1f} "
                      f"({r['recorded_speed_vs_full']:.2f}x) -> est {r['estimated_ms']:6.1f} ({r['estimated_speed_vs_full']:.2f}x) "
                      f"| formation {r['recorded_formation_ms']:.1f} -> {r['fast_formation_ms']:.1f} ms | seg-count mismatches {mismatches}",
                      flush=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)


if __name__ == "__main__":
    main()
