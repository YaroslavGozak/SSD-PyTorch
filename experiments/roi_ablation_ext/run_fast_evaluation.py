"""Re-run the MOT17 evaluation matrix with the fast CA/FULL-TECH decision path.

Methods: FULL, OVERLAP, FCG, CA, FULL-TECH (the compact comparison set), at every
calibration-selected (profile, padding) point, stride 2. New run directories
``fast_c0.10_p{P}_stride2`` next to the existing ``eval_*`` runs (which are not touched).
Resumable: points whose ``summary.json`` exists are skipped. Keeps Windows awake while running.

    python experiments/roi_ablation_ext/run_fast_evaluation.py
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "roi_ablation_ext" / "mot17"
METHODS = ["FULL", "OVERLAP", "FCG", "CA", "FULL-TECH"]
PROFILES = (1920, 640, 320)
STRIDE = 2
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main() -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    for long_side in PROFILES:
        selection = json.loads((OUT / f"L{long_side}" / "selection.json").read_text())
        conf = selection["operational_conf"]
        for padding in selection["operating_points"]:
            run_name = f"fast_c{conf:.2f}_p{padding}_stride{STRIDE}"
            run_dir = OUT / f"L{long_side}" / "evaluation" / "runs" / run_name
            if (run_dir / "summary.json").exists():
                print(f"skip {run_name} (done)", flush=True)
                continue
            if run_dir.exists():
                raise SystemExit(f"{run_dir} exists without summary.json; inspect before re-running")
            print(f"=== L{long_side} padding {padding} -> {run_name}", flush=True)
            started = time.time()
            subprocess.run(
                [sys.executable, "-m", "experiments.roi_ablation_ext.open_loop", "run",
                 "--long-side", str(long_side), "--scope", "evaluation", "--padding", str(padding),
                 "--conf", str(conf), "--frame-stride", str(STRIDE), "--run-name", run_name,
                 "--methods", *METHODS],
                cwd=ROOT, check=True)
            print(f"done {run_name} in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
