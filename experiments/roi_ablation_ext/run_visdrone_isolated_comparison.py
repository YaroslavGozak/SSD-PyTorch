"""VisDrone calibration-scope comparison with every method timed in its own process.

Why: in the shared per-frame loop of ``open_loop run`` the method that runs second on identical tensor shapes is
~35 % faster at L1344 (warm per-shape state), so latencies depend on position in ``--methods``. One process per
(padding, method) removes that position effect. FULL is cache-derived (fixed full-frame shape, always warm),
as in all earlier runs. Run dirs: ``iso_c0.10_p{P}_stride4_{method}`` (one method each).
Resumable; keeps Windows awake; confidence 0.10, stride 4, sequences 182 + 339.

    python experiments/roi_ablation_ext/run_visdrone_isolated_comparison.py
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
BASE = ["OVERLAP", "FCG", "CA", "FULL-TECH"]
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def slug(method: str) -> str:
    return method.lower().replace("-", "_")


def main() -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    for long_side in (1344, 960, 640):
        for padding in PADS[long_side]:
            for method in BASE + PADP[long_side]:
                run_name = f"iso_c{CONF:.2f}_p{padding}_stride{STRIDE}_{slug(method)}"
                run_dir = OUT / f"L{long_side}" / "calibration" / "runs" / run_name
                if (run_dir / "summary.json").exists():
                    continue
                if run_dir.exists():
                    raise SystemExit(f"{run_dir} exists without summary.json; inspect before re-running")
                started = time.time()
                subprocess.run(
                    [sys.executable, "-m", "experiments.roi_ablation_ext.open_loop", "run", "--dataset", "visdrone",
                     "--long-side", str(long_side), "--scope", "calibration", "--padding", str(padding),
                     "--conf", str(CONF), "--frame-stride", str(STRIDE), "--run-name", run_name, "--methods", method],
                    cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                print(f"done {run_name} L{long_side} in {(time.time() - started) / 60:.1f} min", flush=True)
    print("ISO ALL DONE", flush=True)


if __name__ == "__main__":
    main()
