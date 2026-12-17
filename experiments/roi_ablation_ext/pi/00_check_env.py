"""Step 0 - check the Raspberry Pi before anything is downloaded or run.  Read-only; changes nothing.

    cd ~/object-detection/repo && source .venv/bin/activate
    python experiments/roi_ablation_ext/pi/00_check_env.py

Prints OK / WARN / FAIL per item and exits with 1 if anything FAILs. Run it again after every step.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.roi_ablation_ext.pi import pi_common as pc  # noqa: E402

failures = 0


def report(level: str, text: str) -> None:
    global failures
    failures += level == "FAIL"
    print(f"[{level:4s}] {text}", flush=True)


def main() -> None:
    cfg = pc.settings()
    print(f"repo     : {pc.ROOT}\nbase     : {cfg['base']}\ndata root: {cfg['data_root']}\n"
          f"weights  : {cfg['weights']}\noutputs  : {cfg['out']}\nthreads  : {pc.threads()}\n")

    # Python / platform
    report("OK" if sys.version_info[:2] in ((3, 12), (3, 13)) else "WARN",
           f"python {platform.python_version()} (study was run on 3.12.10; the Pi runbook uses 3.13 - both work)")
    report("OK" if platform.machine() in ("aarch64", "arm64") else "WARN",
           f"machine {platform.machine()} ({'Raspberry Pi 64-bit OS' if platform.machine() == 'aarch64' else 'not a 64-bit ARM Pi'})")
    report("OK" if sys.prefix != sys.base_prefix else "WARN", "virtual environment active" if sys.prefix != sys.base_prefix
           else "no virtual environment active (source .venv/bin/activate)")

    # packages (name, pinned version or None)
    expected = {"torch": "2.12.0", "torchvision": "0.27.0", "ultralytics": "8.4.60", "numpy": "1.26.4"}
    for module in ("torch", "torchvision", "ultralytics", "numpy", "cv2", "scipy", "matplotlib", "psutil", "tqdm",
                   "filterpy", "yaml", "threadpoolctl", "PIL"):
        try:
            mod = importlib.import_module(module)
        except Exception as error:  # noqa: BLE001
            report("FAIL", f"import {module}: {type(error).__name__}: {error}")
            continue
        version = getattr(mod, "__version__", "?")
        want = expected.get(module)
        if want and not str(version).startswith(want):
            report("WARN", f"{module} {version} (the desktop study used {want}; results stay valid but record it)")
        else:
            report("OK", f"{module} {version}")
    try:
        import torch
        report("OK" if not torch.cuda.is_available() else "WARN", f"torch CPU threads default {torch.get_num_threads()}; "
               f"mkldnn={torch.backends.mkldnn.is_available()}")
    except Exception:  # noqa: BLE001
        pass

    # `transformers` in this repo is a LOCAL package (repo/transformers/), not the Hugging Face library.
    try:
        from importlib.metadata import version
        report("WARN", f"pip package 'transformers' {version('transformers')} is installed; it can shadow the repo's own "
                       "transformers/ folder (ImportError on transformers.pad_square). Run: pip uninstall transformers")
    except Exception:  # noqa: BLE001 - PackageNotFoundError: the desired state
        report("OK", "no pip 'transformers' package installed (the repo has its own transformers/ folder)")

    # Pi hardware
    hw = pc.hardware_summary()
    print(f"\nhardware : {hw['model']} | cpus {hw['cpu_count']} | RAM {hw['mem_total_gib']} GiB | {hw['system']}")
    tele = hw["telemetry"]
    print(f"telemetry: {tele}")
    if tele["temp_c"] is None:
        report("WARN", "no temperature sensor readable (not a Pi?)")
    elif tele["temp_c"] > 65:
        report("WARN", f"SoC is {tele['temp_c']} C at idle; let it cool / improve cooling before timing runs")
    else:
        report("OK", f"SoC {tele['temp_c']} C")
    if tele["governor"] not in (None, "performance"):
        report("WARN", f"CPU governor is '{tele['governor']}'. For timing runs prefer 'performance': "
                       "echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")
    elif tele["governor"]:
        report("OK", "CPU governor performance")
    if tele["throttled"] not in (None, "0x0"):
        report("WARN", f"vcgencmd get_throttled = {tele['throttled']} (under-voltage/throttling since boot: "
                       "use the official 27 W supply and an active cooler, then reboot)")
    elif tele["throttled"]:
        report("OK", "no throttling flags since boot")
    load = tele["load_avg_1m"]
    if load is not None and load > 0.5:
        report("WARN", f"1-minute load average {load:.2f}: something else is running; stop it before timing runs")

    # disk
    free_gib = shutil.disk_usage(cfg["base"] if cfg["base"].exists() else Path.home()).free / 2**30
    report("OK" if free_gib >= 15 else "FAIL", f"free disk {free_gib:.1f} GiB (need ~15: dataset 1 GiB + caches/outputs)")

    # study files
    for name in ("experiments/roi_ablation_ext/open_loop.py", "experiments/roi_ablation_ext/pi/pi_launch.py",
                 "experiments/cpu_pilot/run_pilot.py", "dataset/mot17.py", "transformers/pad_square.py"):
        report("OK" if (pc.ROOT / name).is_file() else "FAIL",
               f"repo file {name}" + ("" if (pc.ROOT / name).is_file() else
                                      " missing - did you commit and push experiments/roi_ablation_ext/ ? (guide step 2)"))

    # data / weights state
    seqs = [s + "-FRCNN" for s in pc.ALL_SEQUENCES]
    present = [s for s in seqs if (cfg["data_root"] / s / "img1").is_dir()]
    report("OK" if len(present) == len(seqs) else "WARN", f"MOT17 sequences present: {len(present)}/{len(seqs)} (step 4)")
    weights = cfg["weights"]
    if weights.is_file():
        ok = weights.stat().st_size == pc.WEIGHTS_BYTES
        report("OK" if ok else "FAIL", f"weights file present, {weights.stat().st_size} bytes (expected {pc.WEIGHTS_BYTES})")
    else:
        report("WARN", "weights not downloaded yet (step 3)")
    print("\nresult:", "FAILED - fix the FAIL lines" if failures else "no blocking problems")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
