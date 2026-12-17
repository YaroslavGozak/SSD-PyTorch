"""End-to-end shape-bucketing / primitive-cache test (report section 7.9), one process per run.

Conditions (``cond``), each a separate Python process timed in isolation (same protocol as the
isolated matrices; FULL stays cache-derived):
  base      default oneDNN primitive cache (1024), native stride-32 crop shapes, no pre-warm
  g128      default cache, crops/merger pricing on a 128 grid, bucket set pre-warmed (untimed)
  bc        ONEDNN_PRIMITIVE_CACHE_CAPACITY=200000, native shapes, no pre-warm
  bcpw      big cache, native shapes, all 32-multiple shapes pre-warmed (untimed)
  bcg128    big cache + 128 grid + pre-warm
Runs go to ``<dataset>/L*/<scope>/runs/sb_c{conf}_p{P}_stride{S}_{cond}_{method}`` (existing runs untouched).

    python experiments/roi_ablation_ext/run_shape_bucketing_e2e.py --dataset visdrone --long-side 1344 \
        --scope calibration --paddings 17 --stride 4 --conf 0.10
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIG_CACHE = "200000"
CONDITIONS = {  # cond -> (bucket grid, prewarm, big cache)
    "base": (32, False, False),
    "g128": (128, True, False),
    "bc": (32, False, True),
    "bcpw": (32, True, True),
    "bcg128": (128, True, True),
}
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def slug(method: str) -> str:
    return method.lower().replace("-", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="visdrone")
    parser.add_argument("--long-side", type=int, required=True)
    parser.add_argument("--scope", default="calibration")
    parser.add_argument("--paddings", type=int, nargs="+", required=True)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--methods", nargs="+", default=["OVERLAP", "FCG", "CA", "FULL-TECH"])
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "roi_ablation_ext")
    args = parser.parse_args()
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    runs_dir = args.output_root / args.dataset / f"L{args.long_side}" / args.scope / "runs"
    for padding in args.paddings:
        for method in args.methods:          # conditions interleaved per method so drifts are shared
            for cond in args.conditions:
                grid, prewarm, big = CONDITIONS[cond]
                run_name = f"sb_c{args.conf:.2f}_p{padding}_stride{args.stride}_{cond}_{slug(method)}"
                run_dir = runs_dir / run_name
                if (run_dir / "summary.json").exists():
                    continue
                if run_dir.exists():
                    raise SystemExit(f"{run_dir} exists without summary.json; inspect before re-running")
                env = dict(os.environ)
                env.pop("ONEDNN_PRIMITIVE_CACHE_CAPACITY", None)
                if big:
                    env["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = BIG_CACHE
                cmd = [sys.executable, "-m", "experiments.roi_ablation_ext.shape_bucketing", "run",
                       "--bucket-grid", str(grid), *(["--prewarm"] if prewarm else []),
                       "--dataset", args.dataset, "--long-side", str(args.long_side),
                       "--scope", args.scope, "--padding", str(padding), "--conf", str(args.conf),
                       "--frame-stride", str(args.stride), "--run-name", run_name, "--methods", method]
                started = time.time()
                subprocess.run(cmd, cwd=ROOT, check=True, env=env, stdout=subprocess.DEVNULL)
                print(f"done {run_name} in {(time.time() - started) / 60:.1f} min", flush=True)
    print("SHAPE BUCKETING E2E ALL DONE", flush=True)


if __name__ == "__main__":
    main()
