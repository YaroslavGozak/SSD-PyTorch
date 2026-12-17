# MOT17 ROI-merger test on a Raspberry Pi 5 — step-by-step guide

This guide repeats the desktop study's **isolated MOT17 matrix** (report §7.2) on a Raspberry Pi 5: the COCO `yolo26n`
detector, open-loop protocol, methods **OVERLAP, FCG, CA, FULL-TECH** and the PaD-paper variant **PADP** against the **FULL**
full-frame baseline, every method timed in its own process. It needs no AI agent — only the scripts in this folder.

What is re-measured **on the Pi**: the cost model (K, c, τ), every full-frame latency (the FULL baseline), every method's
latency. What is **reused from the desktop** (frozen, calibration-chosen, not re-tuned on the Pi): confidence 0.10 and the
padding lists — L320 `8 16 32 64`, L640 `16 32 64 128`, L1920 `12 24 48 96`. PADP canvases are the study's: L320 `160 192 256`,
L640 `320 384 512`, L1920 `960 1152 1536`. Not included: adaptive τ, closed-loop runs, tracker-padded PAD, VisDrone.

**PADP is special:** its ROIs are previous-frame detections with padding **0**, packed on a fixed square canvas; it does not use the
merger and does not depend on the tracker padding. So it is run **once per canvas per profile** (3 runs per profile), not per
padding, and shows `padp(0)` in the padding column.

> **Honest status:** the scripts were written and exercised on the Windows desktop (download of one sequence over HTTP
> range requests, manifest regeneration, cost profile, full-frame cache, ROI caches, isolated runs incl. PADP, summary, with
> the Pi thread policy). They have **not** been run on a real Pi 5. The Pi-only parts (aarch64 wheels, `vcgencmd`, thermal
> files, tmux) follow the Pi runbook (`final_experiments/RASPBERRY_PI_STAGE3_STAGE4_RUNBOOK.md`). Expect to read an error
> message once or twice; section 12 lists the likely ones.

All paths below assume the runbook layout; change `BASE` if yours differs (everything derives from it, see section 3):

```
~/object-detection/
  repo/                                  git clone of the repository (+ .venv inside)
  data/MOT17/train/MOT17-NN-FRCNN/...    the dataset (section 6)
  models/yolo26n/yolo26n.pt              the weights (section 5)
  outputs/roi_ablation_ext/mot17_pi*/    every result of this test
```

---

## 1. On the desktop: publish the code (once, and again after every change to these scripts)

The study lives on the branch **`roi_formation_ablation_study`**. `*.json`, `*.csv`, `*.pt` and `outputs/` are git-ignored, so
data and results never travel through git (the Pi regenerates them). On the desktop, in the repository root (PowerShell):

```powershell
git branch --show-current                # must print: roi_formation_ablation_study
git status --short                       # commit only experiments/roi_ablation_ext/...; NOT config/voc.yaml (unrelated local change)
git add experiments/roi_ablation_ext
git commit -m "Update MOT17 ROI-merger study / Raspberry Pi scripts"      # skip if there is nothing new
git push -u origin roi_formation_ablation_study
$COMMIT_SHA = (git rev-parse HEAD).Trim(); $COMMIT_SHA        # write this SHA down; the Pi must check out exactly it
```

Also copy the desktop result table to a place you can reach (optional, lets the Pi summary show desktop numbers next to
the Pi numbers): `outputs\roi_ablation_ext\mot17\evaluation_summary\evaluation_table_iso.csv`.

## 2. On the Pi: system packages and the code

Use **64-bit Raspberry Pi OS** (`uname -m` must print `aarch64`), the official 27 W supply and **active cooling** (the fan
case or Active Cooler): a throttling Pi produces meaningless timings.

```bash
sudo apt update
sudo apt install -y git python3-venv python3-pip tmux libgl1 libglib2.0-0
mkdir -p ~/object-detection && cd ~/object-detection
git clone --branch roi_formation_ablation_study https://github.com/YaroslavGozak/SSD-PyTorch.git repo
cd repo
git branch --show-current     # roi_formation_ablation_study
git checkout <COMMIT_SHA from step 1>      # pin the exact commit (detached HEAD is expected)
git rev-parse HEAD            # must equal that SHA
git status --short            # must print nothing (clean tree)
# later, after the desktop pushed new commits:  git fetch origin && git checkout <new SHA>
```

## 3. On the Pi: Python environment

```bash
cd ~/object-detection/repo
python3 --version             # write it down (3.11-3.13 are expected to work; the desktop used 3.12.10)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 3a. check that aarch64 CPU wheels exist for the exact pair the desktop used
python -m pip download --only-binary=:all: --dest /tmp/ssd-pytorch-wheel-check \
  --index-url https://download.pytorch.org/whl/cpu torch==2.12.0 torchvision==0.27.0
```

If 3a fails: stop. Pick a PyTorch/torchvision pair that PyTorch documents for your Python on aarch64, install it instead,
and **write the versions down** — they go into your result record (results stay valid; the comparison to the desktop gets
one more caveat). Otherwise:

```bash
# 3b. install the pair, then everything else without letting pip replace the pair
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.0 torchvision==0.27.0
grep -Ev '^(torch|torchvision)=' requirements313.txt > /tmp/ssd-requirements-pi.txt
python -m pip install -r /tmp/ssd-requirements-pi.txt
python -m pip install -r experiments/roi_ablation_ext/pi/requirements_pi_extra.txt   # scipy, matplotlib only - see the note below
python -m pip check
python -m pip freeze > ~/object-detection/pip-freeze-$(date +%Y%m%d).txt      # part of the record
```

> **Do not `pip install transformers`.** In this repository `transformers` is a *local* package (the folder `repo/transformers/`
> with `pad_square`, `resize_longer_edge`, ...), not the Hugging Face library. The PyPI package of the same name can shadow it and
> break the dataset import (`ImportError: ... transformers.pad_square`). It is therefore not in `requirements_pi_extra.txt`, and
> `00_check_env.py` warns if it finds the pip package. If it is installed: `python -m pip uninstall transformers`, then check again.

Create the environment file used by every later step (**always `source` it first**; thread settings must be identical for
the cost profile and all runs — `3` leaves one core for the OS, as in the runbook):

```bash
cat > ~/object-detection/pi_env.sh <<'EOF'
source ~/object-detection/repo/.venv/bin/activate
cd ~/object-detection/repo
export PI_BASE=$HOME/object-detection
export MOT17_ROOT=$PI_BASE/data/MOT17/train
export SSD_CPU_THREADS=3
export SSD_INTEROP_THREADS=1
export SSD_OPENCV_THREADS=1
export SSD_INFERENCE_DEVICE=cpu
# One output folder == one set of evaluation sequences. Change both lines together (see section 8).
export PI_OUTPUT_ROOT=$PI_BASE/outputs/roi_ablation_ext/mot17_pi
unset PI_EVAL_SEQUENCES          # unset = all 5 evaluation sequences (the desktop scope)
EOF
source ~/object-detection/pi_env.sh
python experiments/roi_ablation_ext/pi/00_check_env.py
```

Step 0 prints OK / WARN / FAIL for Python, packages, hardware, temperature, governor, throttling and disk. FAIL lines
must be fixed; the "MOT17 sequences present" and "weights" WARNs go away after sections 5 and 6.

## 4. Free the Pi for timing

Before **every** timed stage (sections 7–9): close the desktop session if you can (run over SSH), stop other jobs
(`top` should show the CPU idle), and set the governor:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
vcgencmd get_throttled        # must print throttled=0x0 (anything else: power supply or cooling problem; reboot after fixing)
vcgencmd measure_temp
```

Run long jobs inside `tmux` so an SSH drop does not kill them: `tmux new -s roi` (detach `Ctrl-b d`, re-attach
`tmux attach -t roi`). Do not let the Pi sleep or lose power. Everything is resumable (section 11).

## 5. Weights

```bash
source ~/object-detection/pi_env.sh
python experiments/roi_ablation_ext/pi/01_download_weights.py
```

Downloads `yolo26n.pt` from the Ultralytics release (GitHub), puts it at `$PI_BASE/models/yolo26n/yolo26n.pt` and checks
size 5,544,453 bytes and sha256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` — the weights that
produced every desktop result. If GitHub is unreachable, copy the file from the desktop
(`experiments\roi_ablation_ext\weights\yolo26n.pt`) with `scp` and run the script with `--from-file /path/to/yolo26n.pt`.

## 6. MOT17 dataset

The full `MOT17.zip` is 5.9 GB (train+test, three detector variants), but the study needs only the **FRCNN** variant of 7
training sequences (≈ 0.9 GB: 5,330 files). The script reads the zip's index over HTTP range requests and downloads only those
files (resumable, CRC-checked, then compared with the desktop file list and sizes):

```bash
source ~/object-detection/pi_env.sh
python experiments/roi_ablation_ext/pi/02_download_mot17.py --list-only     # 5330 files / ~890 MB expected
python experiments/roi_ablation_ext/pi/02_download_mot17.py                 # takes minutes at ~9 MB/s
python experiments/roi_ablation_ext/pi/02_download_mot17.py --verify-only   # every line must say [OK]
```

(Tested against the real server from the desktop for MOT17-05: 839 files, identical bytes.) Fallbacks, in order of
convenience:

* **Full zip downloaded elsewhere** (browser/desktop, 5.9 GB from <https://motchallenge.net/data/MOT17.zip>), copied to
  the Pi: `python experiments/roi_ablation_ext/pi/02_download_mot17.py --zip /path/MOT17.zip` extracts the same 7 sequences.
* **From the desktop copy** (`E:\Datasets\MOT17\train`), from WSL, as in the Pi runbook:
  `rsync -avh --partial --append-verify --info=progress2 --include='MOT17-*-FRCNN/***' --exclude='*' /mnt/e/Datasets/MOT17/train/ pi@<PI-IP>:~/object-detection/data/MOT17/train/`
  then `--verify-only` on the Pi.

The manifest check of section 7 is a second, stricter proof that the images and annotations equal the desktop's.
MOT17 is for research use under the MOTChallenge terms.

## 7. Prepare: manifest, cost profile, selection, full-frame cache, ROI caches

`03_prepare.py` does it all, resumably. Per profile it measures the **Pi's own** cost model, writes the frozen padding
selection, runs the full-frame detector over every evaluation frame (this defines FULL, timed on the Pi) and derives the
ROI caches. It first checks the weights hash and that the manifest regenerated on the Pi is **IDENTICAL** to the desktop's
(`4f19c073…6352` after line-ending normalisation); on a mismatch it stops.

**Smoke test first (≈ minutes)** — proves the whole chain on the Pi with one short sequence and the cheapest profile, in its own
output folder:

```bash
source ~/object-detection/pi_env.sh
export PI_OUTPUT_ROOT=$PI_BASE/outputs/roi_ablation_ext/mot17_pi_smoke
export PI_EVAL_SEQUENCES=MOT17-05
python experiments/roi_ablation_ext/pi/03_prepare.py --profiles 320 --cost-repetitions 5
python experiments/roi_ablation_ext/pi/04_run_matrix.py --profiles 320 --paddings 16 --stride 4
python experiments/roi_ablation_ext/pi/05_summarize.py --stride 4
```

Do not mix the numbers of this smoke folder with the real ones; it only shows that everything runs. Then the real preparation
(all five evaluation sequences, the desktop scope), cheapest profiles first:

```bash
source ~/object-detection/pi_env.sh            # resets PI_OUTPUT_ROOT=.../mot17_pi and all sequences
python experiments/roi_ablation_ext/pi/03_prepare.py --profiles 320 640
python experiments/roi_ablation_ext/pi/03_prepare.py --profiles 1920       # separately: this is the long one
```

The L1920 full-frame pass runs the detector on 4,137 frames of 1088×1920. It is the most expensive stage of the whole test.
**It cannot resume mid-way**: if it is interrupted, the next call moves the partial cache aside and starts it again. If
you cannot afford that, use a sequence subset (section 8). Cost-profile fit lines (`K=… c=… tau=… R2=…`) are printed;
write them down — that is the Pi's own τ, the number to compare with the desktop's (≈ 79k / 123k / 113k px for
L320 / L640 / L1920).

## 8. Choosing how much to run (tiers)

The desktop ran every profile × 4 paddings × 4 methods at stride 2 (48 runs). A Pi is several times slower per frame, so decide
by measurement: **the plan printout of `04_run_matrix.py --dry-run` uses the full-frame latency measured on your Pi**.

```bash
python experiments/roi_ablation_ext/pi/04_run_matrix.py --dry-run
python experiments/roi_ablation_ext/pi/04_run_matrix.py --dry-run --profiles 1920 --paddings 12 96 --stride 4
```

Levers, from least to most intrusive to comparability with the desktop:

| lever | how | effect |
|---|---|---|
| fewer profiles / paddings / methods | `--profiles 320 640`, `--paddings 16 64`, `--no-padp`, `--methods CA FULL-TECH` | cells you skip are simply absent |
| larger stride | `--stride 4` (desktop: 2) | fewer frames per run; noisier mAP, timing still valid |
| sequence subset | **separate output folder:** `export PI_OUTPUT_ROOT=$PI_BASE/outputs/roi_ablation_ext/mot17_pi_sub; export PI_EVAL_SEQUENCES=MOT17-05,MOT17-11`, then run 03 and 04 again | different scene mix than the desktop; per-run speed ratios are still internal to the Pi |

Rules: (1) one output folder = one sequence set — never change `PI_EVAL_SEQUENCES` inside an existing folder; set both
variables together and keep them identical in steps 03, 04 and 05. (2) Padding values are the frozen desktop points; do not
invent others (the evaluation scope refuses them). (3) Say in your notes which tier you ran; a reduced matrix is a different
experiment from the desktop's, not a faster version of it.

## 9. Run the matrix

```bash
tmux new -s roi
source ~/object-detection/pi_env.sh
python experiments/roi_ablation_ext/pi/04_run_matrix.py --profiles 320 640 --stride 2
# later, separately:
python experiments/roi_ablation_ext/pi/04_run_matrix.py --profiles 1920 --stride 4
```

Per profile it runs one cache-derived FULL run, then for each frozen padding the four methods, then once the three PADP canvases —
**one process each** (e.g. L640: 1 + 4×4 + 3 = 20 runs; all three profiles: 60). `--no-padp` skips PADP;
`--methods PADP-384 CA` runs only the listed ones. Before
each run it waits until the SoC is below 60 °C (`--start-temp`), after each run it sleeps 20 s, and it appends the
temperature, governor, clock and `get_throttled` flags of every run to `pi_runs_log.jsonl`. Per-run console logs are in
`outputs/.../logs/`. Run folders have the same names as on the desktop
(`L640/evaluation/runs/iso_c0.10_p32_stride2_ca`).

Do not touch the Pi while it runs (no builds, no browsing, no second SSH job).

## 10. Summarise

```bash
python experiments/roi_ablation_ext/pi/05_summarize.py --stride 2 [--desktop-csv /path/evaluation_table_iso.csv]
python experiments/roi_ablation_ext/pi/05_summarize.py --stride 4    # a different stride is a different table
```

Writes `pi_evaluation_table_stride{S}.csv` and `.md` in the output folder and prints the table. Columns:
`speed vs FULL` = FULL mean latency ÷ method mean latency (>1 = faster than the full frame); `rel mAP` = mAP50 ÷ FULL mAP50;
`px/full` = tensor pixels relative to a full-frame input; `fallback` = share of frames that fell back to a full frame (for PADP: the ROIs did not fit the canvas, which happens often at the largest canvases and for MOT17-05, a 640×480 sequence); `stalls` = frames slower than 10× the run's median; `throttled` =
`get_throttled` flags seen at the start/end of the run. **Cells with stalls or throttling are suspect**: fix the cause
(cooling, power, background job), then repeat just those cells with a suffix — e.g.
`04_run_matrix.py --profiles 640 --paddings 32 --methods CA --suffix _r2` — and summarise with `--suffix _r2` to compare.

How to read it (as in the desktop report): accuracy columns are directly comparable to the desktop (same data, weights and
caches logic; small differences can come from a different torch/ARM build). Speed numbers are the Pi's own; compare
**ratios to FULL**, not milliseconds. A method that helps on the desktop but not on the Pi, or the reverse, is exactly what this
test is for; remember it is one run per cell (desktop repeats showed run-to-run and order effects of several percent).

## 11. Stop, resume, repeat

* **Interrupted `04`** (SSH drop, reboot): start the same command again. Finished runs (with `summary.json`) are skipped; an
  interrupted run folder is renamed `…_incomplete_<time>` (kept, not deleted) and redone.
* **Interrupted `03`**: start it again; done stages are skipped, an incomplete full-frame cache is moved aside and rebuilt.
* **Repeat for noise:** `--suffix _r2`, `_r3` (section 10).
* Never edit files inside an output folder by hand; delete a whole run folder only if you intend to redo that run.

## 12. If something fails

| symptom | cause / fix |
|---|---|
| `ImportError` mentioning `transformers.pad_square` / `fixed_roi_crop` | the pip `transformers` package shadows the repo's own `transformers/` folder: `python -m pip uninstall transformers` |
| `ImportError: libGL.so.1` | `sudo apt install libgl1 libglib2.0-0` |
| `No matching distribution found for torch==2.12.0` | no aarch64 wheel for your Python: step 3a/3b fallback, record the versions |
| `weights missing or wrong size` / sha mismatch | repeat section 5; do not use other weights |
| `The manifest differs from the desktop's` | the data are not the desktop's files: `02_download_mot17.py --verify-only`, re-download the failing sequence (delete that folder first) |
| `Evaluation must use calibration-selected parameters` | you passed a padding that is not in the frozen list; use the listed ones |
| `…is not prepared (run 03_prepare.py …)` | the profile's cache is missing: run step 7 for it, with the same `PI_OUTPUT_ROOT`/`PI_EVAL_SEQUENCES` |
| file-not-found errors for images | the `MOT17_ROOT` folder lacks a sequence: `02_download_mot17.py --verify-only`; `echo $MOT17_ROOT` |
| `Refusing to overwrite immutable cache` | a cache exists from a different run; use a new `PI_OUTPUT_ROOT` rather than deleting |
| a run was killed (`Killed` in `logs/`) | out of memory: close other programs, add swap, or lower profiles |
| `vcgencmd get_throttled` ≠ `0x0` | under-voltage or thermal limit: power supply/cooling, reboot, repeat the affected cells |

## 13. What to keep / send back

Everything of the test is in `$PI_BASE/outputs/roi_ablation_ext/mot17_pi*/`. For an analysis send at least:
`pi_evaluation_table_stride*.csv/.md`, `pi_runs_log.jsonl`, `pi_environment.json`, `03_calibration/cost/cost_profile_L*.json`
(and the `.csv` beside it), `L*/selection.json`, `L*/evaluation/runs/*/summary.json` and `*_frames.jsonl`, `logs/`, plus the
`pip freeze` file and the commit SHA. Do not send the image folders or `cache/`.

```bash
cd ~/object-detection/outputs/roi_ablation_ext
tar --exclude='cache' --exclude='manifest' -czf ~/roi_pi_results_$(date +%Y%m%d).tar.gz mot17_pi
```

## 14. What the scripts do (for the curious)

| file | purpose |
|---|---|
| `pi_common.py` | locations, frozen settings, telemetry (`/sys/class/thermal`, `vcgencmd`), helpers |
| `pi_launch.py` | runs a study module with the Pi thread policy: the frozen `run_pilot.py` hard-codes 8 threads, so the launcher applies the existing `runtime_threads.install_thread_policy` (3 / 1 / 1) and points the `mot17` dataset spec at the Pi paths — no frozen or study file is edited |
| `00_check_env.py` | read-only environment/hardware check |
| `01_download_weights.py` | weights + sha256 |
| `02_download_mot17.py` | HTTP-range download of the 7 needed sequences + verification (stdlib only) |
| `03_prepare.py` | manifest → cost profile → selection → full-frame cache → ROI caches |
| `04_run_matrix.py` | plan/estimate, isolated runs (OVERLAP/FCG/CA/FULL-TECH per padding, PADP per canvas) with cooldown and telemetry |
| `05_summarize.py` | table, stall and throttle flags, optional desktop columns |
