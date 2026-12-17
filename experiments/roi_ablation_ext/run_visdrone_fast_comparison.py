"""VisDrone calibration-scope merger comparison with the fast CA/FULL-TECH decision path.

Methods: FULL, OVERLAP, FCG, CA, FULL-TECH and the three PADP-<canvas> variants of the profile,
at the same nine paddings (confidence 0.10, stride 4, sequences 182 + 339) as the earlier
``cmp_*`` runs, which are not touched. New run directories ``fast_c0.10_p{P}_stride4``.
Calibration scope only: no ``selection.json`` is needed or written. Resumable; keeps Windows awake.

    python experiments/roi_ablation_ext/run_visdrone_fast_comparison.py
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "roi_ablation_ext" / "visdrone"
CONF, STRIDE = 0.10, 4
PADS = {640: [8, 16, 24, 32, 48, 64, 96, 128, 192], 960: [12, 24, 36, 48, 72, 96, 144, 192, 288],
        1344: [17, 34, 50, 67, 101, 134, 202, 269, 403]}
PADP = {640: ["PADP-320", "PADP-384", "PADP-512"], 960: ["PADP-480", "PADP-576", "PADP-768"],
        1344: ["PADP-672", "PADP-800", "PADP-1056"]}
BASE = ["FULL", "OVERLAP", "FCG", "CA", "FULL-TECH"]
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main() -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    for long_side in (640, 960, 1344):
        for padding in PADS[long_side]:
            run_name = f"fast_c{CONF:.2f}_p{padding}_stride{STRIDE}"
            run_dir = OUT / f"L{long_side}" / "calibration" / "runs" / run_name
            if (run_dir / "summary.json").exists():
                print(f"skip {run_name} L{long_side} (done)", flush=True)
                continue
            if run_dir.exists():
                raise SystemExit(f"{run_dir} exists without summary.json; inspect before re-running")
            print(f"=== L{long_side} padding {padding} -> {run_name}", flush=True)
            started = time.time()
            subprocess.run(
                [sys.executable, "-m", "experiments.roi_ablation_ext.open_loop", "run", "--dataset", "visdrone",
                 "--long-side", str(long_side), "--scope", "calibration", "--padding", str(padding),
                 "--conf", str(CONF), "--frame-stride", str(STRIDE), "--run-name", run_name,
                 "--methods", *BASE, *PADP[long_side]],
                cwd=ROOT, check=True)
            print(f"done {run_name} L{long_side} in {(time.time() - started) / 60:.1f} min", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
