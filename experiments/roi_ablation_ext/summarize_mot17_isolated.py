"""Primary MOT17 evaluation table: every method timed in its own process (``iso_*`` runs).

Clean re-measurements (``_r2`` / ``_r3`` after a stall or machine disturbance) are preferred over the original run
(``_r3`` over ``_r2``); every substitution is recorded. FULL is cache-derived (fixed full-frame shape) and is taken
from the shared-loop ``fast_*`` run (identical in all runs). Same columns as ``evaluation_table_fast.csv`` plus
``shared_loop_speed_vs_full`` (the order-biased shared-loop number for comparison).

Writes ``mot17/evaluation_summary/evaluation_table_iso.csv`` and ``substitutions_iso.txt``. Read-only on runs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17"
METHODS = ["OVERLAP", "FCG", "CA", "FULL-TECH"]
PROFILES = (320, 640, 1920)
STRIDE = 2
FIELDS = ["profile", "padding", "method", "mAP50", "rel_mAP50", "rel_mAP50_95", "latency_ms", "latency_median_ms",
          "speed_vs_full", "speed_vs_full_median", "px_over_full", "fallback_frame_rate", "gt90_coverage",
          "rel_mAP50_seq_min", "rel_mAP50_seq_max", "shared_loop_speed_vs_full", "source_run"]


def slug(m: str) -> str:
    return m.lower().replace("-", "_")


def load(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text(encoding="utf-8"))["methods"]


def row(L, pad, meth, v, full, src, shared_speed):
    a, fa = v["all"], full["all"]
    seqs = sorted(k for k in full if k.startswith("seq:"))
    rel_seq = [v[s]["mAP50"] / full[s]["mAP50"] for s in seqs if full[s]["mAP50"] > 0]
    fb = a["fallback_reasons"]
    return {"profile": L, "padding": pad, "method": meth, "mAP50": a["mAP50"], "rel_mAP50": a["mAP50"] / fa["mAP50"],
            "rel_mAP50_95": a["mAP50_95"] / fa["mAP50_95"], "latency_ms": a["latency_mean_ms"],
            "latency_median_ms": a["latency_median_ms"], "speed_vs_full": fa["latency_mean_ms"] / a["latency_mean_ms"],
            "speed_vs_full_median": fa["latency_median_ms"] / a["latency_median_ms"],
            "px_over_full": a["tensor_pixels_over_full_frame_input"],
            "fallback_frame_rate": (sum(fb.values()) if fb else 0) / a["num_frames"],
            "gt90_coverage": a["gt_90_percent_coverage"], "rel_mAP50_seq_min": min(rel_seq),
            "rel_mAP50_seq_max": max(rel_seq), "shared_loop_speed_vs_full": shared_speed, "source_run": src}


def main() -> None:
    import pandas as pd
    shared = pd.read_csv(OUT / "evaluation_summary" / "evaluation_table_fast.csv")
    rows, subs = [], []
    for L in PROFILES:
        sel = json.loads((OUT / f"L{L}" / "selection.json").read_text(encoding="utf-8"))
        conf = sel["operational_conf"]
        runs = OUT / f"L{L}" / "evaluation" / "runs"
        for pad in sel["operating_points"]:
            fast_dir = runs / f"fast_c{conf:.2f}_p{pad}_stride{STRIDE}"
            full = load(fast_dir)["FULL"]
            rows.append(row(L, pad, "FULL", full, full, fast_dir.name, 1.0))
            for m in METHODS:
                base = runs / f"iso_c{conf:.2f}_p{pad}_stride{STRIDE}_{slug(m)}"
                run = base
                for suffix in ("_r3", "_r2"):
                    cand = base.with_name(base.name + suffix)
                    if (cand / "summary.json").exists():
                        run = cand
                        subs.append(f"L{L} pad {pad}: {m} taken from {run.name} (replaces {base.name})")
                        break
                sh = shared[(shared.profile == L) & (shared.padding == pad) & (shared.method == m)]
                rows.append(row(L, pad, m, load(run)[m], full, run.name,
                                float(sh.speed_vs_full.iloc[0]) if len(sh) else ""))
    dest = OUT / "evaluation_summary"
    with (dest / "evaluation_table_iso.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (dest / "substitutions_iso.txt").write_text("\n".join(subs) + "\n", encoding="utf-8")
    print(len(rows), "rows;", len(subs), "substitutions")
    for s in subs:
        print("NOTE", s)


if __name__ == "__main__":
    main()
