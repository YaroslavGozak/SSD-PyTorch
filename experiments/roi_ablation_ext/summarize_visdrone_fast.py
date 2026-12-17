"""Summarise the VisDrone fast-merger comparison (calibration scope, stride 4, conf 0.10).

Reads ``L*/calibration/runs/fast_c0.10_p{P}_stride4`` and substitutes methods that have a clean
``..._rerun_tails`` re-measurement (stall contamination). Also joins the earlier ``cmp_*`` runs
(reference merger for FULL-TECH; FCG/PADP identical in accuracy) for comparison.
Writes ``outputs/roi_ablation_ext/visdrone/fast_comparison/``: ``fast_comparison_table.csv``,
``substitutions.txt``. Read-only on all run directories.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "roi_ablation_ext" / "visdrone"
DEST = OUT / "fast_comparison"
FIELDS = ["profile", "padding", "method", "slice", "frames", "mAP50", "mAP50_95", "recall50", "latency_mean_ms", "latency_median_ms",
          "full_mAP50", "full_latency_mean_ms", "rel_mAP50", "speed_vs_full", "formation_ms", "inference_ms", "formation_share",
          "tensor_pixels_over_full", "forwards_per_frame", "mean_candidate_rois", "mean_segments", "fallback_frame_share",
          "ref_cmp_mAP50", "ref_cmp_latency_mean_ms", "ref_cmp_speed_vs_full", "source_run"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    rows, subs = [], []
    for prof_dir in sorted(OUT.glob("L[0-9]*"), key=lambda p: int(p.name[1:])):
        runs = prof_dir / "calibration" / "runs"
        for run in sorted(runs.glob("fast_c0.10_p*_stride4")):
            pad = int(re.search(r"_p(\d+)_", run.name).group(1))
            summ = load(run / "summary.json")
            methods = {m: (v, run.name) for m, v in summ["methods"].items()}
            rr = runs / f"{run.name}_rerun_tails"
            if (rr / "summary.json").exists():
                for m, v in load(rr / "summary.json")["methods"].items():
                    methods[m] = (v, rr.name)
                    subs.append(f"{prof_dir.name} p{pad} {m}: {run.name} -> {rr.name}")
            ref = runs / f"cmp_c0.10_p{pad}_stride4" / "summary.json"
            ref_m = load(ref)["methods"] if ref.exists() else {}
            full = methods["FULL"][0]["all"]
            for m, (v, src) in methods.items():
                for sl, d in v.items():
                    if sl not in ("all",) and not sl.startswith("seq:"):
                        continue
                    f_sl = methods["FULL"][0][sl]
                    n = max(d.get("num_frames", 1), 1)
                    form, inf = d.get("roi_formation_s", 0.0) * 1000 / n, d.get("inference_s", 0.0) * 1000 / n
                    fb = sum(d.get("fallback_reasons", {}).values()) / n if isinstance(d.get("fallback_reasons"), dict) else ""
                    rm = ref_m.get(m, {}).get(sl)
                    rows.append({
                        "profile": prof_dir.name, "padding": pad, "method": m, "slice": sl, "frames": n,
                        "mAP50": d["mAP50"], "mAP50_95": d["mAP50_95"], "recall50": d["recall50"],
                        "latency_mean_ms": d["latency_mean_ms"], "latency_median_ms": d["latency_median_ms"],
                        "full_mAP50": f_sl["mAP50"], "full_latency_mean_ms": f_sl["latency_mean_ms"],
                        "rel_mAP50": d["mAP50"] / f_sl["mAP50"], "speed_vs_full": f_sl["latency_mean_ms"] / d["latency_mean_ms"],
                        "formation_ms": form, "inference_ms": inf, "formation_share": form / d["latency_mean_ms"],
                        "tensor_pixels_over_full": d.get("tensor_pixels_over_full_frame_input", ""),
                        "forwards_per_frame": d.get("executed_network_forwards", 0) / n,
                        "mean_candidate_rois": d.get("mean_candidate_rois", ""), "mean_segments": d.get("mean_method_segments", ""),
                        "fallback_frame_share": fb,
                        "ref_cmp_mAP50": rm["mAP50"] if rm else "", "ref_cmp_latency_mean_ms": rm["latency_mean_ms"] if rm else "",
                        "ref_cmp_speed_vs_full": (f_sl["latency_mean_ms"] / rm["latency_mean_ms"]) if rm else "",
                        "source_run": src})
    with (DEST / "fast_comparison_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (DEST / "substitutions.txt").write_text("\n".join(subs) + "\n", encoding="utf-8")
    print(len(rows), "rows;", len(subs), "substitutions")


if __name__ == "__main__":
    main()
