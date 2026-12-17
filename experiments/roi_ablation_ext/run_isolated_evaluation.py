"""MOT17 evaluation matrix with every method timed in its own process (no shared per-frame loop).

Methods OVERLAP, FCG, CA, FULL-TECH (fast CA/FULL-TECH) at every calibration-selected (profile, padding), stride 2.
FULL is cache-derived (fixed full-frame shape). Run dirs ``iso_c0.10_p{P}_stride2_{method}`` next to the existing
``eval_*`` / ``fast_*`` runs (not touched). Resumable; aborts on a dir without summary.json; keeps Windows awake.

    python experiments/roi_ablation_ext/run_isolated_evaluation.py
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
METHODS = ["OVERLAP", "FCG", "CA", "FULL-TECH"]
PROFILES = (1920, 640, 320)
STRIDE = 2
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def slug(m: str) -> str:
    return m.lower().replace("-", "_")


def main() -> None:
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    for long_side in PROFILES:
        selection = json.loads((OUT / f"L{long_side}" / "selection.json").read_text())
        conf = selection["operational_conf"]
        for padding in selection["operating_points"]:
            for method in METHODS:
                run_name = f"iso_c{conf:.2f}_p{padding}_stride{STRIDE}_{slug(method)}"
                run_dir = OUT / f"L{long_side}" / "evaluation" / "runs" / run_name
                if (run_dir / "summary.json").exists():
                    continue
                if run_dir.exists():
                    raise SystemExit(f"{run_dir} exists without summary.json; inspect before re-running")
                started = time.time()
                subprocess.run(
                    [sys.executable, "-m", "experiments.roi_ablation_ext.open_loop", "run",
                     "--long-side", str(long_side), "--scope", "evaluation", "--padding", str(padding),
                     "--conf", str(conf), "--frame-stride", str(STRIDE), "--run-name", run_name, "--methods", method],
                    cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                print(f"done {run_name} L{long_side} in {(time.time() - started) / 60:.1f} min", flush=True)
    print("MOT17 ISO ALL DONE", flush=True)


if __name__ == "__main__":
    main()
