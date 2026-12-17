"""Step 6 - the timed matrix: every method in its OWN process (isolated protocol of the desktop study, §7.2).

    python experiments/roi_ablation_ext/pi/04_run_matrix.py --dry-run              # plan + time estimate, runs nothing
    python experiments/roi_ablation_ext/pi/04_run_matrix.py --profiles 320 --stride 4   # a first, short pass
    python experiments/roi_ablation_ext/pi/04_run_matrix.py                         # the full matrix (very long on a Pi)

For each profile and each calibration-frozen padding it runs OVERLAP, FCG, CA, FULL-TECH (and one FULL run per profile,
which is cache-derived) at the chosen --stride. Run directories are named exactly like the desktop's
(iso_c0.10_p{P}_stride{S}_{method}) under $PI_OUTPUT_ROOT/L{L}/evaluation/runs/.

Safe to interrupt: finished runs (summary.json present) are skipped on restart. A directory without summary.json is an
interrupted run; it is moved aside (never deleted) before being redone. Between runs the script waits for the SoC to cool
below --start-temp and logs temperature/governor/throttle flags of every run to pi_runs_log.jsonl.
Keep the Pi idle (no desktop session, no other jobs) while this runs; use tmux/screen or nohup.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.roi_ablation_ext.pi import pi_common as pc  # noqa: E402

OVERHEAD_S = 0.03  # rough per-frame allowance for JPEG decode, ROI formation and merging (not measured on the Pi)


def mean_full_s(cache: Path) -> tuple[float, int]:
    total, count = 0.0, 0
    with (cache / "full_detections.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            total += row["inference_s"] + row["postprocess_s"]
            count += 1
    return total / max(count, 1), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=int, nargs="+", default=sorted(pc.OPERATING_POINTS), choices=sorted(pc.OPERATING_POINTS))
    parser.add_argument("--paddings", type=int, nargs="+", default=None, help="subset of the frozen paddings (default: all)")
    parser.add_argument("--methods", nargs="+", default=None, choices=pc.METHODS + pc.ALL_PADP,
                        help="default: OVERLAP FCG CA FULL-TECH (per padding) plus the PADP canvases of the profile (once)")
    parser.add_argument("--no-padp", action="store_true", help="skip the PADP runs")
    parser.add_argument("--stride", type=int, default=2, help="evaluate every Nth frame (desktop: 2). Larger = faster, noisier")
    parser.add_argument("--suffix", default="", help="e.g. _r2 for a repeat measurement of the same cell")
    parser.add_argument("--start-temp", type=float, default=60.0, help="wait until the SoC is below this (deg C) before each run")
    parser.add_argument("--cooldown-s", type=float, default=20.0)
    parser.add_argument("--no-full", action="store_true", help="skip the cache-derived FULL run of each profile")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = pc.settings()
    out, weights = cfg["out"], cfg["weights"]

    plan, estimate_s = [], 0.0
    for long_side in args.profiles:
        name = f"L{long_side}"
        selection = out / name / "selection.json"
        cache = out / name / "evaluation" / "cache"
        if not selection.is_file() or not (cache / "full_cache_metadata.json").is_file():
            sys.exit(f"{name} is not prepared (run 03_prepare.py --profiles {long_side})")
        points = json.loads(selection.read_text(encoding="utf-8"))["operating_points"]
        paddings = [p for p in points if args.paddings is None or p in args.paddings]
        if not paddings:
            sys.exit(f"{name}: none of --paddings {args.paddings} is a frozen point {points}")
        full_s, frames = mean_full_s(cache)
        run_frames = -(-frames // args.stride)
        per_run_s = run_frames * (full_s + OVERHEAD_S)
        print(f"{name}: {frames} frames, full-frame mean {full_s * 1000:.0f} ms on this Pi -> stride {args.stride}: "
              f"{run_frames} frames/run, ~{per_run_s / 60:.0f} min per run (rough)")
        chosen = args.methods if args.methods is not None else pc.METHODS + ([] if args.no_padp else pc.PADP_METHODS[long_side])
        per_padding = [m for m in chosen if m in pc.METHODS]
        padp = [m for m in chosen if m in pc.PADP_METHODS[long_side]]  # canvases of other profiles are ignored here
        cells = [(long_side, paddings[0], "FULL")] if not args.no_full else []
        cells += [(long_side, p, m) for p in paddings for m in per_padding]
        cells += [(long_side, paddings[0], m) for m in padp]  # PADP ignores the tracker padding: once per profile
        for cell in cells:
            plan.append(cell)
            estimate_s += per_run_s * (0.15 if cell[2] == "FULL" else 1.0) + 25  # +process start / warm-up
    print(f"\nplanned runs: {len(plan)} (incl. one cache-derived FULL and one run per PADP canvas for each profile); rough total {estimate_s / 3600:.1f} h (FULL runs only read the cache; "
          "estimate = frames x (full-frame latency + 30 ms)). Real runs are often faster for ROI methods, slower for FCG/CA.")
    if args.dry_run:
        return

    log = out / "pi_runs_log.jsonl"
    started_all = time.time()
    for index, (long_side, padding, method) in enumerate(plan, 1):
        name = run_name = pc.run_name(padding, args.stride, method, args.suffix)
        if method == "FULL":
            name = run_name = pc.run_name(padding, args.stride, "FULL", args.suffix)
        run_dir = out / f"L{long_side}" / "evaluation" / "runs" / run_name
        if (run_dir / "summary.json").exists():
            print(f"[{index}/{len(plan)}] skip (done) L{long_side} {run_name}")
            continue
        if run_dir.exists():
            aside = run_dir.with_name(f"{run_dir.name}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
            run_dir.rename(aside)
            print(f"  interrupted run moved aside: {aside.name}")
        temp = pc.wait_until_cool(args.start_temp)
        before = pc.telemetry()
        print(f"[{index}/{len(plan)}] L{long_side} pad {padding} {method}  start {before['time']}  "
              f"{temp} C  throttled={before['throttled']}", flush=True)
        log_dir = out / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with (log_dir / f"L{long_side}_{run_name}.log").open("w", encoding="utf-8") as stream:
            code = subprocess.run(
                pc.launch_command("open_loop", ["run", "--long-side", long_side, "--scope", "evaluation",
                                                "--padding", padding, "--conf", pc.CONF, "--frame-stride", args.stride,
                                                "--run-name", run_name, "--methods", method, "--weights", weights]),
                cwd=pc.ROOT, env=pc.child_env(), stdout=stream, stderr=subprocess.STDOUT).returncode
        after = pc.telemetry()
        record = {"profile": long_side, "padding": padding, "method": method, "run": run_name, "exit_code": code,
                  "seconds": round(time.time() - started, 1), "before": before, "after": after}
        pc.append_jsonl(log, record)
        flag = "" if after["throttled"] in (None, "0x0") else f"  !! throttled={after['throttled']} (timing suspect)"
        print(f"    exit {code} in {(time.time() - started) / 60:.1f} min, end {after['temp_c']} C{flag}", flush=True)
        if code != 0:
            sys.exit(f"run failed (see {log_dir}); fix the cause, then start this script again to resume")
        time.sleep(args.cooldown_s)
    print(f"\nMATRIX DONE in {(time.time() - started_all) / 3600:.2f} h. Next: 05_summarize.py --stride {args.stride}")


if __name__ == "__main__":
    main()
