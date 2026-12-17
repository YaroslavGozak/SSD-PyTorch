"""Run one study module under the Raspberry Pi runtime policy, without editing any study/frozen file.

    python -m experiments.roi_ablation_ext.pi.pi_launch experiments.roi_ablation_ext.open_loop run --long-side 640 ...

What it changes for the child module (in this process only):
  * CPU threads: the frozen ``experiments/cpu_pilot/run_pilot.py`` hard-codes 8 intra-op threads. The existing
    ``runtime_threads.install_thread_policy`` (used by the earlier Pi benchmark) replaces it with
    SSD_CPU_THREADS / SSD_INTEROP_THREADS / SSD_OPENCV_THREADS (default 3 / 1 / 1, as in the Pi runbook).
  * CPU model for the runtime metadata: the frozen ``_cpu_model`` raises on a Pi; the existing ``cpu_model_fallback`` is used.
  * Locations: the registered ``mot17`` dataset spec gets the Pi output root (PI_OUTPUT_ROOT), the data root (MOT17_ROOT)
    and, optionally, a subset of the evaluation sequences (PI_EVAL_SEQUENCES).
"""
from __future__ import annotations

import dataclasses
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _patch_spec() -> None:
    from experiments.roi_ablation_ext import dataset_spec

    original = dataset_spec.SPECS["mot17"]
    out = os.environ.get("PI_OUTPUT_ROOT")
    data = os.environ.get("MOT17_ROOT")
    sequences = tuple(s for s in os.environ.get("PI_EVAL_SEQUENCES", "").split(",") if s)

    def patched():
        spec = original()
        changes = {}
        if out:
            changes.update(output_root=Path(out), manifest=Path(out) / "manifest" / "frames.jsonl")
        if data:
            changes["data_root"] = Path(data)
        if sequences:
            changes["evaluation"] = sequences
        return dataclasses.replace(spec, **changes)

    dataset_spec.SPECS["mot17"] = patched


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    module, rest = sys.argv[1], sys.argv[2:]
    _patch_spec()
    from experiments.cpu_pilot import run_pilot
    from experiments.cpu_pilot.runtime_threads import install_thread_policy

    policy = SimpleNamespace(
        cpu_threads=int(os.environ.get("SSD_CPU_THREADS", "3")),
        interop_threads=int(os.environ.get("SSD_INTEROP_THREADS", "1")),
        opencv_threads=int(os.environ.get("SSD_OPENCV_THREADS", "1")),
    )
    install_thread_policy(run_pilot, policy)
    # run_pilot._cpu_model only knows Windows / platform.processor(); on a Pi both are empty and it raises. The Pi
    # benchmark already ships a fallback (device-tree model, then /proc/cpuinfo) - use it, as pi_runtime.py does.
    from experiments.cpu_pilot.portable_paths import cpu_model_fallback
    run_pilot._cpu_model = cpu_model_fallback
    sys.argv = [module, *rest]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
