"""Step 7 - turn the isolated runs into one table (CSV + Markdown) and flag suspect timings.

    python experiments/roi_ablation_ext/pi/05_summarize.py --stride 2 [--suffix ""] [--desktop-csv evaluation_table_iso.csv]

Per (profile, padding, method): mAP50 and mAP50 relative to FULL, mean/median/p95 latency, speed vs FULL (mean and median),
tensor pixels relative to a full frame, fallback rate, slowest frame, number of stall frames (> 10x the run's median frame
time) and whether the run's start/end telemetry showed throttling. FULL is the cache-derived run of the same profile
(identical accuracy in every run; its latency was measured on this Pi during build-full).

Inputs are read-only. --desktop-csv (optional) is the desktop file outputs/roi_ablation_ext/mot17/evaluation_summary/
evaluation_table_iso.csv copied to the Pi; adds the desktop speed and rel mAP next to the Pi numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.roi_ablation_ext.pi import pi_common as pc  # noqa: E402

FIELDS = ["profile", "padding", "method", "n_frames", "mAP50", "rel_mAP50", "latency_mean_ms", "latency_median_ms",
          "latency_p95_ms", "speed_vs_full", "speed_vs_full_median", "px_over_full", "fallback_frame_rate",
          "slowest_frame_ms", "stall_frames", "throttled_flag", "desktop_speed_vs_full", "desktop_rel_mAP50", "run"]


def load_summary(run_dir: Path, method: str) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["methods"][method]["all"]


def frame_stats(run_dir: Path, method: str) -> tuple[float, int]:
    times = []
    with (run_dir / f"{pc.slug(method)}_frames.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            times.append(json.loads(line)["total_latency_s"])
    median = statistics.median(times)
    return max(times) * 1000, sum(1 for t in times if t > 10 * median)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--desktop-csv", type=Path, default=None)
    args = parser.parse_args()
    out = pc.settings()["out"]

    desktop = {}
    if args.desktop_csv:
        with args.desktop_csv.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                desktop[(int(row["profile"]), int(row["padding"]), row["method"])] = row
    throttled = {}
    log = out / "pi_runs_log.jsonl"
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            flags = {rec["before"].get("throttled"), rec["after"].get("throttled")} - {None, "0x0"}
            throttled[rec["run"]] = ",".join(sorted(flags))

    rows, missing = [], []

    def add_row(long_side, padding, method, run_dir, full):
        a = load_summary(run_dir, method)
        slowest, stalls = frame_stats(run_dir, method)
        fb = a["fallback_reasons"]
        ref = desktop.get((long_side, padding, method), {}) if padding != "" else {}
        rows.append({
            "profile": long_side, "padding": padding, "method": method, "n_frames": a["num_frames"], "mAP50": a["mAP50"],
            "rel_mAP50": a["mAP50"] / full["mAP50"] if full["mAP50"] else "", "latency_mean_ms": a["latency_mean_ms"],
            "latency_median_ms": a["latency_median_ms"], "latency_p95_ms": a["latency_p95_ms"],
            "speed_vs_full": full["latency_mean_ms"] / a["latency_mean_ms"],
            "speed_vs_full_median": full["latency_median_ms"] / a["latency_median_ms"],
            "px_over_full": a["tensor_pixels_over_full_frame_input"],
            "fallback_frame_rate": (sum(fb.values()) if fb else 0) / a["num_frames"],
            "slowest_frame_ms": slowest, "stall_frames": stalls, "throttled_flag": throttled.get(run_dir.name, ""),
            "desktop_speed_vs_full": ref.get("speed_vs_full", ""), "desktop_rel_mAP50": ref.get("rel_mAP50", ""),
            "run": run_dir.name})

    for long_side in sorted(pc.OPERATING_POINTS):
        runs = out / f"L{long_side}" / "evaluation" / "runs"
        selection = out / f"L{long_side}" / "selection.json"
        if not selection.is_file():
            continue
        full_dirs = sorted(runs.glob(f"iso_c{pc.CONF:.2f}_p*_stride{args.stride}_full{args.suffix}"))
        full_dirs = [d for d in full_dirs if (d / "summary.json").exists()]
        if not full_dirs:
            continue
        full = load_summary(full_dirs[0], "FULL")
        rows.append({"profile": long_side, "padding": "", "method": "FULL", "n_frames": full["num_frames"], "mAP50": full["mAP50"],
                     "rel_mAP50": 1.0, "latency_mean_ms": full["latency_mean_ms"], "latency_median_ms": full["latency_median_ms"],
                     "latency_p95_ms": full["latency_p95_ms"], "speed_vs_full": 1.0, "speed_vs_full_median": 1.0,
                     "px_over_full": 1.0, "run": full_dirs[0].name})
        for padding in json.loads(selection.read_text(encoding="utf-8"))["operating_points"]:
            for method in pc.METHODS:
                name = pc.run_name(padding, args.stride, method, args.suffix)
                run_dir = runs / name
                if not (run_dir / "summary.json").exists():
                    missing.append(f"L{long_side} p{padding} {method}")
                    continue
                add_row(long_side, padding, method, run_dir, full)
        for method in pc.PADP_METHODS[long_side]:  # one run per canvas (padding 0; the run's padding label is irrelevant)
            found = [d for d in sorted(runs.glob(f"iso_c{pc.CONF:.2f}_p*_stride{args.stride}_{pc.slug(method)}{args.suffix}"))
                     if (d / "summary.json").exists()]
            if found:
                add_row(long_side, "padp(0)", method, found[0], full)
            else:
                missing.append(f"L{long_side} {method}")
    if not rows:
        sys.exit("no finished runs found for this --stride/--suffix")
    dest = out / f"pi_evaluation_table_stride{args.stride}{args.suffix}.csv"
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value, spec):
        return format(value, spec) if isinstance(value, (int, float)) else (str(value) if value != "" else "-")

    md = ["| L | pad | method | frames | mAP50 | rel mAP | mean ms | median ms | speed vs FULL | desktop speed | px/full | fallback | stalls | throttled |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["profile"], r["padding"] or "-", r["method"], r["n_frames"], fmt(r["mAP50"], ".3f"), fmt(r["rel_mAP50"], ".3f"),
            fmt(r["latency_mean_ms"], ".1f"), fmt(r["latency_median_ms"], ".1f"), fmt(r["speed_vs_full"], ".2f"),
            fmt(float(r["desktop_speed_vs_full"]) if r.get("desktop_speed_vs_full") not in ("", None) else "", ".2f"),
            fmt(r["px_over_full"], ".2f"), fmt(r.get("fallback_frame_rate", ""), ".2f"), fmt(r.get("stall_frames", ""), "d"),
            r.get("throttled_flag") or "-"))
    (out / f"pi_evaluation_table_stride{args.stride}{args.suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {dest}")
    if missing:
        print(f"\nnot finished / missing ({len(missing)}): {', '.join(missing)}")
    suspect = [r for r in rows if r.get("stall_frames") or r.get("throttled_flag")]
    if suspect:
        print("\nSUSPECT TIMINGS (stall frames or throttling) - repeat these cells with --suffix _r2 after fixing the cause:")
        for r in suspect:
            print(f"  L{r['profile']} p{r['padding']} {r['method']}: stalls={r.get('stall_frames')} throttled={r.get('throttled_flag') or '-'}")


if __name__ == "__main__":
    main()
