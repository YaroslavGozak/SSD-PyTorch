"""Diagnostics for an adaptive cost model (K, c, tau = K / c) - no detector is run.

(1) ``effective``: per isolated MOT17 evaluation run, least-squares fit of the measured per-frame detector time
    ``inference_s = K_eff * forwards + c_eff * tensor_pixels`` (frames with forwards only, no intercept) and the
    ratio to the offline-fitted (K, c). Descriptive only: nothing is selected from evaluation data.
(2) ``sensitivity``: calibration scope. Re-run the fast cost-aware merge on the cached ROIs with K scaled by m
    (c fixed, i.e. tau * m) and score the segments with the offline coefficients. Shows how much the merge
    decision depends on tau at all, i.e. the headroom an adaptive tau could use.

    python -I experiments/roi_ablation_ext/tau_diagnostics.py effective|sensitivity [--long-side 1920]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17"


def coefficients(long_side: int):
    fit = json.loads((OUT / "03_calibration" / "cost" / f"cost_profile_L{long_side}.json").read_text())["fit"]
    return {"K_ms": float(fit["K_ms"]), "c_ms_per_pixel": float(fit["c_ms_per_pixel"])}


def _read(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def iso_dir(long_side: int, padding: int, slug: str) -> Path:
    runs = OUT / f"L{long_side}" / "evaluation" / "runs"
    for suffix in ("_r3", "_r2", ""):
        d = runs / f"iso_c0.10_p{padding}_stride2_{slug}{suffix}"
        if (d / "summary.json").exists():
            return d
    raise FileNotFoundError(slug)


def effective(args) -> None:
    print("profile pad method | K_eff ms  c_eff e-5 | tau_eff px (offline) | R2 | measured/offline-model")
    for ls in (320, 640, 1920):
        co = coefficients(ls)
        tau0 = co["K_ms"] / co["c_ms_per_pixel"]
        sel = json.loads((OUT / f"L{ls}" / "selection.json").read_text())
        for pad in sel["operating_points"]:
            for slug in ("overlap", "fcg", "ca", "full_tech"):
                rows = [r for r in _read(iso_dir(ls, pad, slug) / f"{slug}_frames.jsonl") if r["executed_network_forwards"] > 0
                        and not r.get("fallback_reason")]
                n = np.array([r["executed_network_forwards"] for r in rows], float)
                px = np.array([r["tensor_pixels"] for r in rows], float)
                t = np.array([r["inference_s"] for r in rows]) * 1000
                a = np.c_[n, px]
                (k, c), *_ = np.linalg.lstsq(a, t, rcond=None)
                pred = a @ np.array([k, c])
                r2 = 1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()
                model = co["K_ms"] * n + co["c_ms_per_pixel"] * px
                print(f"L{ls:<5d} {pad:3d} {slug:9s} | {k:6.1f}  {c*1e5:6.2f} | {k/c if c > 0 else float('nan'):9.0f} ({tau0:.0f}) | "
                      f"{r2:.2f} | {t.sum()/model.sum():.2f}  n={len(rows)}")


def sensitivity(args) -> None:
    from experiments.roi_ablation import stage02_runner as stage02
    from experiments.roi_ablation_ext import caches
    from experiments.roi_ablation_ext.fast_merger import FastAffineCostMerger
    from experiments.roi_ablation_ext.fast_shape import fast_effective_shape

    mults = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    for ls in args.long_sides:
        co = coefficients(ls)
        cache = OUT / f"L{ls}" / "calibration" / "cache"
        full_rows, meta = caches.load_full_cache(cache)
        # tensor size of this profile = max shape recorded by any evaluation run of the profile
        sel = json.loads((OUT / f"L{ls}" / "selection.json").read_text())
        probe = _read(iso_dir(ls, sel["operating_points"][0], "ca") / "ca_frames.jsonl")
        tensor_hw = tuple(max(s[i] for r in probe for s in r["tensor_shapes_hw"]) for i in (0, 1))
        full_cost = co["K_ms"] + co["c_ms_per_pixel"] * tensor_hw[0] * tensor_hw[1]
        for pad in sel["operating_points"]:
            roi_rows, _ = caches.load_roi_cache(cache / caches.roi_config_name(sel["operational_conf"], pad), full_rows, meta)
            print(f"L{ls} pad {pad}: tensor {tensor_hw}, tau0 = {co['K_ms']/co['c_ms_per_pixel']:.0f}px, A_full = {tensor_hw[0]*tensor_hw[1]}")
            for m in mults:
                c2 = {"K_ms": co["K_ms"] * m, "c_ms_per_pixel": co["c_ms_per_pixel"]}
                nseg, area, cost, fb = [], [], [], 0
                frames = 0
                for full_row, roi in zip(full_rows, roi_rows):
                    if roi["forced_full_frame"]:
                        continue
                    frames += 1
                    fh, fw = map(int, full_row["frame_hw"])
                    rois = stage02._convert_rois_between_spaces(
                        [list(map(int, r)) for r in roi["candidate_rois_xyxy"]], (fw, fh), (tensor_hw[1], tensor_hw[0]))
                    if not rois:
                        continue
                    shape = fast_effective_shape(tensor_hw, (fh, fw), 32)
                    segs = FastAffineCostMerger(c2)(rois, effective_shape=shape)
                    shapes = [shape(s) for s in segs]
                    c_true = sum(co["K_ms"] + co["c_ms_per_pixel"] * h * w for h, w in shapes)
                    if c_true >= full_cost:      # FULL-TECH fallback (priced with the offline model)
                        fb += 1
                        c_true = full_cost
                    nseg.append(len(segs)); area.append(sum(h * w for h, w in shapes) / (tensor_hw[0] * tensor_hw[1])); cost.append(c_true)
                print(f"   K x{m:<4}: segments {np.mean(nseg):5.2f}  area/full {np.mean(area):5.2f}  "
                      f"model cost/frame {np.mean(cost):6.1f} ms (full {full_cost:.1f})  would-fall-back-to-full {fb/max(frames,1):.0%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("effective")
    s = sub.add_parser("sensitivity")
    s.add_argument("--long-sides", type=int, nargs="+", default=[1920])
    a = ap.parse_args()
    {"effective": effective, "sensitivity": sensitivity}[a.cmd](a)


if __name__ == "__main__":
    main()
