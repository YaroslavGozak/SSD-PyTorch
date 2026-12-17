"""Summarise the end-to-end shape-bucketing / primitive-cache runs (report section 7.9).

Reads ``<dataset>/L*/<scope>/runs/sb_c{conf}_p{P}_stride{S}_{cond}_{method}`` (run_shape_bucketing_e2e.py) and
writes ``outputs/roi_ablation_ext/shape_bucketing/e2e_<dataset>_L<ls>_p<P>.csv`` (+ probe/compare/scan JSONs are
already in that folder). Speed = FULL cache latency / method latency (FULL from the ``fast_*`` run of the same point).

    python -I experiments/roi_ablation_ext/summarize_shape_bucketing.py --dataset visdrone --long-side 1344 --padding 17 --stride 4
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONDS = ["base", "g128", "bc", "bcpw", "bcg128"]
METHODS = [("overlap", "OVERLAP"), ("fcg", "FCG"), ("ca", "CA"), ("full_tech", "FULL-TECH")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--long-side", type=int, required=True)
    ap.add_argument("--scope", default="calibration")
    ap.add_argument("--padding", type=int, required=True)
    ap.add_argument("--stride", type=int, required=True)
    ap.add_argument("--conf", type=float, default=0.10)
    a = ap.parse_args()
    out_root = ROOT / "outputs" / "roi_ablation_ext"
    runs = out_root / a.dataset / f"L{a.long_side}" / a.scope / "runs"
    stem = f"c{a.conf:.2f}_p{a.padding}_stride{a.stride}"
    full = json.loads((runs / f"fast_{stem}" / "summary.json").read_text())["methods"]["FULL"]["all"]
    rows = []
    for slug, method in METHODS:
        for cond in CONDS:
            d = runs / f"sb_{stem}_{cond}_{slug}"
            s = json.loads((d / "summary.json").read_text())["methods"][method]["all"]
            fr = [json.loads(l) for l in (d / f"{slug}_frames.jsonl").read_text(encoding="utf-8").splitlines()]
            fwd = sum(r["executed_network_forwards"] for r in fr)
            inf = sum(r["inference_s"] for r in fr)
            tot = np.array([r["total_latency_s"] for r in fr])
            rows.append({
                "method": method, "condition": cond, "frames": len(fr), "forwards": fwd,
                "latency_mean_ms": round(s["latency_mean_ms"], 2),
                "inference_ms_per_forward": round(1000 * inf / max(fwd, 1), 2),
                "speed_vs_full": round(full["latency_mean_ms"] / s["latency_mean_ms"], 3),
                "rel_mAP50": round(s["mAP50"] / full["mAP50"], 4),
                "tensor_px_over_full": round(s["tensor_pixels_over_full_frame_input"], 3),
                "stall_frames": int((tot > max(0.5, 5 * np.median(tot))).sum()),
                "max_frame_s": round(float(tot.max()), 3)})
    path = out_root / "shape_bucketing" / f"e2e_{a.dataset}_L{a.long_side}_p{a.padding}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(path, f"FULL {full['latency_mean_ms']:.1f} ms, mAP50 {full['mAP50']:.4f}")


if __name__ == "__main__":
    main()
