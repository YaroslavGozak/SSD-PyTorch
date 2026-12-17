"""Step 5 - build everything the timed runs need: manifest, cost profile, frozen selection, full-frame cache, ROI caches.

    python experiments/roi_ablation_ext/pi/03_prepare.py [--profiles 320 640 1920] [--cost-repetitions 15]

Resumable: every stage is skipped when its output exists. Order per profile:
  manifest (once)  ->  cost_profile (fresh PI-ONLY K, c, tau)  ->  selection.json (the desktop's frozen paddings)
  ->  build-full (full-frame detection of every evaluation frame, timed on THIS machine)  ->  derive-roi per padding.
Nothing from the desktop's timing is copied: the cost model is re-measured here, and the full-frame latencies that define
"FULL" are measured here. Only the calibration-chosen operating points (conf 0.10 and the padding lists) are reused.

The Pi must be idle while this runs (it also produces timings). Use `tmux`/`screen` or `nohup` for long profiles.
Environment: MOT17_ROOT, PI_OUTPUT_ROOT, PI_EVAL_SEQUENCES (subset of evaluation sequences), SSD_CPU_THREADS (default 3).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.roi_ablation_ext.pi import pi_common as pc  # noqa: E402

NOTES = ("Operating points frozen from the desktop CALIBRATION sequences (MOT17-09, MOT17-10) of the same study; "
         "not re-tuned on the Raspberry Pi and not tuned on any evaluation data. Tracker padding in model-input pixels.")
EVIDENCE = ["desktop: outputs/roi_ablation_ext/mot17/L{L}/selection.json (copied values)"]


def stage(label: str):
    print(f"\n=== {label}  [{time.strftime('%H:%M:%S')}]", flush=True)
    return time.time()


def done(started: float) -> None:
    print(f"    finished in {(time.time() - started) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=int, nargs="+", default=[320, 640, 1920], choices=sorted(pc.OPERATING_POINTS))
    parser.add_argument("--cost-repetitions", type=int, default=15)
    parser.add_argument("--allow-manifest-mismatch", action="store_true",
                        help="continue if the manifest differs from the desktop one (data not byte-identical!)")
    args = parser.parse_args()
    cfg = pc.settings()
    out, weights, data = cfg["out"], cfg["weights"], cfg["data_root"]
    out.mkdir(parents=True, exist_ok=True)

    if not weights.is_file() or weights.stat().st_size != pc.WEIGHTS_BYTES:
        sys.exit(f"weights missing or wrong size: {weights} (run 01_download_weights.py)")
    if pc.sha256_file(weights) != pc.WEIGHTS_SHA256:
        sys.exit("weights sha256 differs from the desktop weights")
    pc.write_json(out / "pi_environment.json", {"hardware": pc.hardware_summary(), "git": pc.git_state(),
                                                  "eval_sequences": pc.eval_sequences(), "threads": pc.threads(),
                                                  "recorded": time.strftime("%Y-%m-%dT%H:%M:%S")})

    # --- manifest -----------------------------------------------------------------------------------------------
    manifest = out / "manifest" / "frames.jsonl"
    if not manifest.is_file():
        t = stage("manifest")
        pc.run_launched("mot17_manifest", ["--data-root", data, "--output-dir", out / "manifest"])
        done(t)
    digest = pc.sha256_file(manifest, normalise_crlf=True)
    same = digest == pc.MANIFEST_SHA256_LF
    print(f"manifest sha256 (LF-normalised) {digest}\n  desktop {pc.MANIFEST_SHA256_LF}  -> {'IDENTICAL' if same else 'DIFFERENT'}")
    if not same and not args.allow_manifest_mismatch:
        sys.exit("The manifest differs from the desktop's: the images/annotations are not the same files. "
                 "Re-run 02_download_mot17.py --verify-only; pass --allow-manifest-mismatch only if you accept this.")

    for long_side in args.profiles:
        name = f"L{long_side}"
        print(f"\n################ profile {name} ################")
        # --- cost profile (Pi-only) ---------------------------------------------------------------------------------
        cost_file = out / "03_calibration" / "cost" / f"cost_profile_{name}.json"
        if cost_file.is_file():
            print(f"cost profile exists: {cost_file.name}")
        else:
            t = stage(f"{name}: cost profile ({args.cost_repetitions} repetitions per shape)")
            pc.run_launched("cost_profile", ["--long-side", long_side, "--repetitions", args.cost_repetitions,
                                              "--weights", weights])
            done(t)
        # --- frozen selection ---------------------------------------------------------------------------------------
        selection = out / name / "selection.json"
        if not selection.is_file():
            pc.run_launched("open_loop", ["write-selection", "--long-side", long_side, "--conf", pc.CONF,
                                          "--paddings", *pc.OPERATING_POINTS[long_side], "--notes", NOTES,
                                          "--evidence", *[e.format(L=long_side) for e in EVIDENCE]], quiet=True)
        print(f"selection: {selection}")
        # --- full-frame cache (timed on the Pi) --------------------------------------------------------------------
        cache = out / name / "evaluation" / "cache"
        full, meta = cache / "full_detections.jsonl", cache / "full_cache_metadata.json"
        if full.is_file() and not meta.is_file():
            aside = cache.with_name(f"cache_incomplete_{time.strftime('%Y%m%d_%H%M%S')}")
            shutil.move(str(cache), str(aside))  # an interrupted build-full cannot resume; keep the remains
            print(f"incomplete cache moved aside: {aside}")
        if meta.is_file():
            print("full-frame cache exists")
        else:
            t = stage(f"{name}: full-frame detection of every evaluation frame (long; keep the Pi idle)")
            pc.run_launched("open_loop", ["build-full", "--long-side", long_side, "--scope", "evaluation",
                                          "--weights", weights])
            done(t)
        # --- ROI caches ---------------------------------------------------------------------------------------------
        for padding in pc.OPERATING_POINTS[long_side]:
            roi = cache / f"rois_c{pc.CONF:.2f}_p{padding}"
            if roi.is_dir() and any(roi.iterdir()):
                print(f"ROI cache exists: {roi.name}")
                continue
            pc.run_launched("open_loop", ["derive-roi", "--long-side", long_side, "--scope", "evaluation",
                                          "--padding", padding, "--conf", pc.CONF, "--weights", weights])
            print(f"ROI cache written: {roi.name}")
    print("\nPREPARE DONE. Next: python experiments/roi_ablation_ext/pi/04_run_matrix.py --dry-run")


if __name__ == "__main__":
    main()
