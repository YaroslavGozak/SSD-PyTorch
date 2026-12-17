"""Shared helpers of the Raspberry Pi scripts (paths, child-process environment, hardware telemetry).

Only the standard library is imported here, so every Pi script can be started before the
Python dependencies are installed (step 0 reports what is missing).

Layout (the one of final_experiments/RASPBERRY_PI_STAGE3_STAGE4_RUNBOOK.md):

    $PI_BASE/                      default: parent of the repo folder when it is called "repo",
      repo/                        else ~/object-detection
      data/MOT17/train/MOT17-NN-FRCNN/{img1,gt,seqinfo.ini}
      models/yolo26n/yolo26n.pt
      outputs/roi_ablation_ext/mot17_pi/      all results of this study on the Pi

Every location can be overridden: PI_BASE, MOT17_ROOT, PI_WEIGHTS, PI_OUTPUT_ROOT.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
MODULE_PREFIX = "experiments.roi_ablation_ext"

# Frozen on the desktop from CALIBRATION sequences only (MOT17-09, MOT17-10); never re-tuned on the Pi.
CONF = 0.10
OPERATING_POINTS: Dict[int, List[int]] = {320: [8, 16, 32, 64], 640: [16, 32, 64, 128], 1920: [12, 24, 48, 96]}
ALL_EVAL_SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-11", "MOT17-13"]
ALL_SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
METHODS = ["OVERLAP", "FCG", "CA", "FULL-TECH"]
# PaD-paper variant: ROIs are previous-frame detections with padding 0, packed on a fixed square canvas. It does not use
# the merger and does not depend on the tracker padding, so it is run ONCE per profile (not per padding).
PADP_CANVASES: Dict[int, List[int]] = {320: [160, 192, 256], 640: [320, 384, 512], 1920: [960, 1152, 1536]}
PADP_METHODS = {size: [f"PADP-{c}" for c in canvases] for size, canvases in PADP_CANVASES.items()}
ALL_PADP = [m for methods in PADP_METHODS.values() for m in methods]

WEIGHTS_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
WEIGHTS_BYTES = 5544453
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
# sha256 of frames.jsonl after normalising CRLF -> LF (the desktop file was written with CRLF on Windows)
MANIFEST_SHA256_LF = "4f19c073766330a469c1800d048af2645dc8f64f718833c890f271455f876352"


def base_dir() -> Path:
    if os.environ.get("PI_BASE"):
        return Path(os.environ["PI_BASE"]).expanduser().resolve()
    if ROOT.name == "repo":
        return ROOT.parent
    return Path.home() / "object-detection"


def settings() -> Dict[str, Path]:
    base = base_dir()
    return {
        "base": base,
        "data_root": Path(os.environ.get("MOT17_ROOT", base / "data" / "MOT17" / "train")).expanduser(),
        "weights": Path(os.environ.get("PI_WEIGHTS", base / "models" / "yolo26n" / "yolo26n.pt")).expanduser(),
        "out": Path(os.environ.get("PI_OUTPUT_ROOT", base / "outputs" / "roi_ablation_ext" / "mot17_pi")).expanduser(),
    }


def threads() -> Dict[str, int]:
    return {"cpu": int(os.environ.get("SSD_CPU_THREADS", "3")),
            "interop": int(os.environ.get("SSD_INTEROP_THREADS", "1")),
            "opencv": int(os.environ.get("SSD_OPENCV_THREADS", "1"))}


def eval_sequences() -> List[str]:
    """Evaluation sequences used on this machine (``PI_EVAL_SEQUENCES=MOT17-05,MOT17-11`` selects a subset)."""
    raw = os.environ.get("PI_EVAL_SEQUENCES", "").strip()
    if not raw:
        return list(ALL_EVAL_SEQUENCES)
    chosen = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = sorted(set(chosen) - set(ALL_EVAL_SEQUENCES))
    if unknown:
        raise SystemExit(f"PI_EVAL_SEQUENCES: unknown {unknown}; choose from {ALL_EVAL_SEQUENCES}")
    return [s for s in ALL_EVAL_SEQUENCES if s in chosen]


def child_env() -> Dict[str, str]:
    cfg = settings()
    env = dict(os.environ)
    env.update({
        "MOT17_ROOT": str(cfg["data_root"]),
        "PI_OUTPUT_ROOT": str(cfg["out"]),
        "PI_EVAL_SEQUENCES": ",".join(eval_sequences()),
        "SSD_CPU_THREADS": str(threads()["cpu"]),
        "SSD_INTEROP_THREADS": str(threads()["interop"]),
        "SSD_OPENCV_THREADS": str(threads()["opencv"]),
        "SSD_INFERENCE_DEVICE": "cpu",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    })
    return env


def launch_command(module: str, args: Sequence[str]) -> List[str]:
    """Run ``experiments.roi_ablation_ext.<module>`` under the Pi thread policy (see pi_launch.py)."""
    return [sys.executable, "-m", f"{MODULE_PREFIX}.pi.pi_launch", f"{MODULE_PREFIX}.{module}", *map(str, args)]


def run_launched(module: str, args: Sequence[str], *, quiet: bool = False) -> None:
    """Run one study module in a fresh process; raise on a non-zero exit."""
    subprocess.run(launch_command(module, args), cwd=ROOT, env=child_env(), check=True,
                   stdout=subprocess.DEVNULL if quiet else None)


# ----------------------------------------------------------------------------- telemetry (Linux / Pi)
def _read(path: str) -> Optional[str]:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def temperature_c() -> Optional[float]:
    raw = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(raw) / 1000.0, 1) if raw and raw.lstrip("-").isdigit() else None


def _vcgencmd(*args: str) -> Optional[str]:
    exe = shutil.which("vcgencmd")
    if not exe:
        return None
    try:
        return subprocess.run([exe, *args], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def telemetry() -> Dict[str, object]:
    """Temperature, governor, clock and throttle flags (``get_throttled`` != 0x0 means under-voltage/throttling
    happened since boot - the timing of that run is suspect)."""
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "temp_c": temperature_c(),
        "governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "cur_freq_mhz": (int(v) // 1000 if (v := _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")) and v.isdigit() else None),
        "throttled": (_vcgencmd("get_throttled") or "").replace("throttled=", "") or None,
        "load_avg_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
    }


def wait_until_cool(limit_c: float, timeout_s: float = 900.0) -> Optional[float]:
    """Block until the SoC is below ``limit_c`` (or the timeout passes); returns the last temperature."""
    deadline = time.time() + timeout_s
    temp = temperature_c()
    while temp is not None and temp > limit_c and time.time() < deadline:
        time.sleep(10)
        temp = temperature_c()
    return temp


def hardware_summary() -> Dict[str, object]:
    cpu = _read("/proc/device-tree/model") or platform.processor() or platform.machine()
    mem = None
    meminfo = _read("/proc/meminfo")
    if meminfo:
        mem = round(int(meminfo.splitlines()[0].split()[1]) / 1024 / 1024, 2)
    return {"model": (cpu or "").replace("\x00", ""), "machine": platform.machine(), "system": platform.platform(),
            "python": sys.version.split()[0], "cpu_count": os.cpu_count(), "mem_total_gib": mem,
            "os_release": (_read("/etc/os-release") or "").splitlines()[:2],
            "vcgencmd_version": (_vcgencmd("version") or "").replace("\n", " | ") or None,
            "threads": threads(), "telemetry": telemetry()}


def git_state() -> Dict[str, object]:
    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    return {"commit": git("rev-parse", "HEAD"), "dirty_files": git("status", "--porcelain").splitlines()[:20]}


def write_json(path: Path, doc: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def append_jsonl(path: Path, doc: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(doc) + "\n")


def sha256_file(path: Path, normalise_crlf: bool = False) -> str:
    import hashlib
    digest = hashlib.sha256()
    if normalise_crlf:
        digest.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
        return digest.hexdigest()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(method: str) -> str:
    return method.lower().replace("-", "_")


def run_name(padding: int, stride: int, method: str, suffix: str = "") -> str:
    return f"iso_c{CONF:.2f}_p{padding}_stride{stride}_{slug(method)}{suffix}"
