"""Primary VisDrone comparison table: every method timed in its own process (``iso_*`` runs; ``*_r2`` = clean
re-measurement after a stall, preferred when present). FULL = cache-derived (shared by all runs).
Adds the shared-loop numbers (``fast_*`` runs, order-biased) and the original reference ``cmp_*`` numbers for comparison.
Writes ``visdrone/isolated_comparison/isolated_comparison_table.csv`` and ``substitutions.txt``. Read-only on runs."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "roi_ablation_ext" / "visdrone"
DEST = OUT / "isolated_comparison"
PADS = {640: [8, 16, 24, 32, 48, 64, 96, 128, 192], 960: [12, 24, 36, 48, 72, 96, 144, 192, 288],
        1344: [17, 34, 50, 67, 101, 134, 202, 269, 403]}
PADP = {640: ["PADP-320", "PADP-384", "PADP-512"], 960: ["PADP-480", "PADP-576", "PADP-768"],
        1344: ["PADP-672", "PADP-800", "PADP-1056"]}
METHODS = ["OVERLAP", "FCG", "CA", "FULL-TECH"]
FIELDS = ["profile", "padding", "method", "slice", "frames", "mAP50", "mAP50_95", "recall50", "latency_mean_ms", "latency_median_ms",
          "full_mAP50", "full_latency_mean_ms", "rel_mAP50", "speed_vs_full", "formation_ms", "inference_ms", "formation_share",
          "tensor_pixels_over_full", "forwards_per_frame", "mean_candidate_rois", "mean_segments", "fallback_frame_share",
          "shared_loop_speed_vs_full", "reference_cmp_speed_vs_full", "source_run"]


def slug(m: str) -> str:
    return m.lower().replace("-", "_")


def main() -> None:
    import pandas as pd
    DEST.mkdir(parents=True, exist_ok=True)
    shared = pd.read_csv(OUT / "fast_comparison" / "fast_comparison_table.csv")
    rows, subs = [], []
    for L, pads in PADS.items():
        runs = OUT / f"L{L}" / "calibration" / "runs"
        for pad in pads:
            full_run = json.loads((runs / f"fast_c0.10_p{pad}_stride4" / "summary.json").read_text(encoding="utf-8"))["methods"]["FULL"]
            ref = runs / f"cmp_c0.10_p{pad}_stride4" / "summary.json"
            ref_m = json.loads(ref.read_text(encoding="utf-8"))["methods"] if ref.exists() else {}
            for m in METHODS + PADP[L]:
                base = runs / f"iso_c0.10_p{pad}_stride4_{slug(m)}"
                run = base.with_name(base.name + "_r2")
                if (run / "summary.json").exists():
                    subs.append(f"L{L} p{pad} {m}: {base.name} -> {run.name}")
                else:
                    run = base
                v = json.loads((run / "summary.json").read_text(encoding="utf-8"))["methods"][m]
                for sl, d in v.items():
                    if sl != "all" and not sl.startswith("seq:"):
                        continue
                    f_sl = full_run[sl]
                    n = max(d.get("num_frames", 1), 1)
                    form, inf = d.get("roi_formation_s", 0.0) * 1000 / n, d.get("inference_s", 0.0) * 1000 / n
                    fb = sum(d["fallback_reasons"].values()) / n if isinstance(d.get("fallback_reasons"), dict) else ""
                    sh = shared[(shared.profile == f"L{L}") & (shared.padding == pad) & (shared.method == m) & (shared.slice == sl)]
                    rm = ref_m.get(m, {}).get(sl)
                    rows.append({"profile": f"L{L}", "padding": pad, "method": m, "slice": sl, "frames": n, "mAP50": d["mAP50"],
                                 "mAP50_95": d["mAP50_95"], "recall50": d["recall50"], "latency_mean_ms": d["latency_mean_ms"],
                                 "latency_median_ms": d["latency_median_ms"], "full_mAP50": f_sl["mAP50"],
                                 "full_latency_mean_ms": f_sl["latency_mean_ms"], "rel_mAP50": d["mAP50"] / f_sl["mAP50"],
                                 "speed_vs_full": f_sl["latency_mean_ms"] / d["latency_mean_ms"], "formation_ms": form,
                                 "inference_ms": inf, "formation_share": form / d["latency_mean_ms"],
                                 "tensor_pixels_over_full": d.get("tensor_pixels_over_full_frame_input", ""),
                                 "forwards_per_frame": d.get("executed_network_forwards", 0) / n,
                                 "mean_candidate_rois": d.get("mean_candidate_rois", ""), "mean_segments": d.get("mean_method_segments", ""),
                                 "fallback_frame_share": fb,
                                 "shared_loop_speed_vs_full": float(sh.speed_vs_full.iloc[0]) if len(sh) else "",
                                 "reference_cmp_speed_vs_full": (f_sl["latency_mean_ms"] / rm["latency_mean_ms"]) if rm else "",
                                 "source_run": run.name})
    with (DEST / "isolated_comparison_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (DEST / "substitutions.txt").write_text("\n".join(subs) + "\n", encoding="utf-8")
    print(len(rows), "rows;", len(subs), "substitutions")


if __name__ == "__main__":
    main()
