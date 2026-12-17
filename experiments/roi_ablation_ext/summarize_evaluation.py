"""Aggregate evaluation-scope open-loop runs into one table (CSV + markdown).

Reads ``L{L}/evaluation/runs/eval_c{conf}_p{P}_stride{S}/summary.json`` and, where a
``..._rerun_<method>`` directory exists (a clean re-measurement of one method after
a timing contamination, e.g. machine sleep), substitutes that method's row and
records the substitution in the output.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

CONF = "0.10"


def _runs(root: Path, long_side: int, stride: int, prefix: str = "eval"):
    runs = root / f"L{long_side}" / "evaluation" / "runs"
    pat = re.compile(rf"^{prefix}_c{CONF}_p(\d+)_stride{stride}(?:_rerun_(.+))?$")
    base, reruns = {}, {}
    for d in sorted(runs.glob(f"{prefix}_*")):
        m = pat.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        data = json.loads((d / "summary.json").read_text())["methods"]
        if m.group(2):
            reruns.setdefault(int(m.group(1)), []).append((d.name, data))
        else:
            base[int(m.group(1))] = (d.name, data)
    return base, reruns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/roi_ablation_ext/mot17"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--prefix", choices=("eval", "fast"), default="eval",
                    help="eval = original runs (reference CA); fast = fast-merger re-run (writes *_fast files)")
    args = ap.parse_args()
    rows, notes = [], []
    for L in (320, 640, 1920):
        base, reruns = _runs(args.root, L, args.stride, args.prefix)
        for pad, (name, methods) in sorted(base.items()):
            methods = dict(methods)
            for rname, rdata in reruns.get(pad, []):
                for meth, v in rdata.items():
                    notes.append(f"L{L} pad {pad}: {meth} taken from {rname} (replaces {name})")
                    methods[meth] = v
            full = methods["FULL"]["all"]
            seqs = sorted(k for k in methods["FULL"] if k.startswith("seq:"))
            for meth, v in methods.items():
                a = v["all"]
                rel_seq = [
                    v[s]["mAP50"] / methods["FULL"][s]["mAP50"] for s in seqs if methods["FULL"][s]["mAP50"] > 0
                ]
                rows.append(
                    {
                        "profile": L,
                        "padding": pad,
                        "method": meth,
                        "mAP50": a["mAP50"],
                        "rel_mAP50": a["mAP50"] / full["mAP50"],
                        "rel_mAP50_95": a["mAP50_95"] / full["mAP50_95"],
                        "latency_ms": a["latency_mean_ms"],
                        "latency_median_ms": a["latency_median_ms"],
                        "speed_vs_full": full["latency_mean_ms"] / a["latency_mean_ms"],
                        "speed_vs_full_median": full["latency_median_ms"] / a["latency_median_ms"],
                        "px_over_full": a["tensor_pixels_over_full_frame_input"],
                        "fallback_frame_rate": (sum(a["fallback_reasons"].values()) if a["fallback_reasons"] else 0)
                        / a["num_frames"],
                        "gt90_coverage": a["gt_90_percent_coverage"],
                        "rel_mAP50_seq_min": min(rel_seq),
                        "rel_mAP50_seq_max": max(rel_seq),
                        "source_run": name,
                    }
                )
    suffix = "" if args.prefix == "eval" else "_fast"
    out = args.root / "evaluation_summary"
    out.mkdir(exist_ok=True)
    with (out / f"evaluation_table{suffix}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"substitutions{suffix}.txt").write_text("\n".join(notes) + "\n")
    print(f"{len(rows)} rows -> {out}")
    for n in notes:
        print("NOTE", n)


if __name__ == "__main__":
    main()
