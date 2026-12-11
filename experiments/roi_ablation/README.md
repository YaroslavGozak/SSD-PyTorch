# ROI ablation method components

This package adds method utilities to the existing detector, dataset, tracker,
and evaluator path. It does not create an alternate training pipeline or modify
existing experiment outputs.

## Reused dissertation components

| Existing component | Location | Reuse |
|---|---|---|
| Common ImageNet-VID validation manifest and class schema | `final_experiments/01_audit/val_manifest.jsonl`; `final_experiments/01_audit/audit_report.md` | Keep its 5,064-frame order, video IDs, labels, and evaluator semantics. |
| Selected detectors and frozen inputs | `experiments/final_end_to_end_benchmark.py`; `final_experiments/pilot_20261117/configs/`; `final_experiments/FINAL_EXPERIMENTS_MANIFEST.md` | Reuse either the selected YOLO26n or ROI-SSD-MobileNet checkpoint, model-specific config, preprocessing, class map, and frozen Stage 3 operational settings; no retraining. |
| Previous-frame ROI proposals | `tools/trackers/static_padding_tracker.py` | Build one sequential, immutable `StaticPaddingTracker` cache using the frozen Stage 3 operational confidence and padding; reset at video boundaries. |
| Crop handling, coordinate transforms, NMS, inference | `tools/helpers/pipeline.py` | Use its preprocessed tensor, ROI crop, detector inference, coordinate mapping, and global NMS helpers. |
| Cost-aware merger and calibration | `experiments/cpu_pilot/run_pilot.py`; `experiments/final_end_to_end_benchmark.py` | Reuse `AffineCostMerger`, the affine cost model, and Stage 4 cost-profile validation/calibration. |
| Quality evaluator | `tools/infer.py` (`compute_map`) | Reuse the existing mAP/recall implementation for each controlled method. |

## Pack and Detect

Primary source: Kumar et al., *Pack and Detect: Fast Object Detection in
Videos Using Region-of-Interest Packing*, arXiv:1809.01701, §§4.1–4.2 and
Fig. 5: <https://arxiv.org/abs/1809.01701>.

The paper describes anchor frames and previous-frame detections; ROI
intersection components are enclosed and repeatedly made non-overlapping;
the boxes are packed without resizing into a reduced image; context is greedily
expanded in one axis and then the other; an un-packable frame falls back to
full-frame inference. The paper's experiment reports an anchor interval of 5,
a 150x150 reduced input, and ROI confidence 0.2. These are source experiment
settings, not automatically valid settings for the current checkpoints.

No author-maintained PaD implementation was identified. The paper's text refers
to Fig. 5 for layout selection without fully specifying all tie-breaking and
failure details. Accordingly `pack_rois` is explicitly a **controlled
adaptation**, not a paper-faithful implementation:

- ROIs are accepted independently from any proposal/tracker module.
- Positive-area overlaps are merged to enclosing rectangles; touching edges
  remain separate under half-open rectangle semantics.
- A deterministic equal-grid layout is chosen by maximum occupied tile area.
- Tiles keep their native pixel scale; no ROI is resized.
- Greedy context expansion is limited by the assigned grid slot, image bounds,
  and neighboring ROIs.
- A fit failure returns every unplaced ROI and an explicit fallback reason.
- A packed detection must be contained in exactly one tile. Seam-crossing
  detections are rejected with a record so they cannot be silently assigned to
  the wrong source region.
- `remap_packed_detections` restores tile offsets and frame/model scale, then
  the existing `tools.helpers.pipeline.merge_detections_nms` performs the
  class-wise global NMS across remapped predictions.
- Packing metadata records input/canvas shapes, tile shapes, per-axis object
  scale, proposal-to-tile context padding, tile count, and explicit failure
  reason. The shared tracker retains the detector padding used to form the
  original proposals.

The Stage 02 runner uses the Stage 4 `StaticPaddingTracker` policy for shared
ROI proposals: operational confidence and padding come from the frozen,
model-specific Stage 3 selection (YOLO26n: 0.1 and 64 model-input pixels;
ROI-SSD-MobileNet: 0.5 and 128), padding is scaled from the configured 320x320
model input to the source frame, and hold-last is disabled. YOLO crops are
snapped to its stride-32 grid; SSD crops retain native integer dimensions. The
full-frame detection cache retains the Stage 4
evaluation threshold (0.01); the tracker applies its separate operational
threshold when creating next-frame ROIs. Tracker state resets at video
boundaries. This is an intentional, user-directed deviation from
`ai_docs/ablation_study/02_controlled.md`, which originally specified SORT, so
that Stage 02 uses the same ROI policy as Stage 4. The paper's interval and
detector settings differ from the frozen dissertation setup; all controlled
methods therefore share the existing every-tenth-frame keyframe and empty-ROI
full-frame fallback.

The earlier `02_controlled` and `02_controlled_retimed` outputs used SORT's
wrapper defaults. They are preserved as historical results and are not
results for this Stage 4-aligned tracker configuration. Use a fresh output
directory for the aligned run:

The runner accepts `--model yolo26n` or `--model roi_ssd_mobilenet`. Each model
has isolated cost calibration, immutable caches, and output directories. The
completed SSD results remain unchanged. For YOLO, the nominal PaD canvas 150
is not a legal stride-32 input, so it is represented by the nearest larger
aligned canvas, 160; the other canvases (192 and 256) are already aligned.
This stride-compatible 160 canvas is an explicit controlled adaptation, not
the paper's exact 150-pixel setting.

## FocusChip Generator

Primary source: Najibi et al., *AutoFocus: Efficient Multi-Scale Inference*,
arXiv:1812.01600, §§4.1–4.3 and Algorithm 1:
<https://arxiv.org/abs/1812.01600>.

The authors' public [SNIPER/AutoFocus repository](https://github.com/mahyarnajibi/SNIPER)
contains `lib/chips/chips_inference.py`, `lib/iterators/MNIteratorTestAutoFocus.py`,
and `configs/faster/sniper_res101_e2e_autofocus.yml`. The original method
predicts learned FocusPixels on a stride-16 feature map, thresholds the
probabilities, dilates, finds connected components, enforces minimum chip
dimensions, merges overlapping chips, and applies focus-stacking boundary
rules across pyramid scales. Its published configuration uses scale-specific
thresholds and chip parameters.

This package does **not** implement the learned FocusPixel head, multi-scale
detector, or full focus stacking. `build_priority_map` instead rasterizes a
shared ROI set conservatively at a declared cell size; `generate_focus_chips`
then applies the geometric generator. Its defaults (cell size 16, threshold
0.5 for the binary proposal map, dilation 3, minimum chip 16 cells) are a
fixed, source-informed controlled adaptation, not claimed AutoFocus defaults.
`overlap_only_chips` is separately available as the overlap-only baseline.

## Stage 02 controlled open-loop comparison

The runner is `experiments/roi_ablation/stage02_runner.py`. It does not update
the shared Stage 4 tracker from crop-method predictions: ROI proposals for
each frame come only from the preceding full-frame detections. GT is used only
after inference for evaluation and coverage metrics. The experiment is
open-loop and makes no closed-loop error-accumulation claim.

Create a new output directory for each immutable run. The commands below run
the locked MobileNet model on CPU, first recalibrate the affine cost model on
the disjoint 320-frame calibration split, then run smoke on three complete
sequences, and only then build full caches and evaluate the 5,064-frame source
manifest:

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase calibrate --output-dir outputs\roi_ablation\02_stage4_aligned
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase cache --scope smoke --smoke-videos 3 --output-dir outputs\roi_ablation\02_stage4_aligned
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase smoke --smoke-videos 3 --output-dir outputs\roi_ablation\02_stage4_aligned
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase cache --scope full --output-dir outputs\roi_ablation\02_stage4_aligned
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase evaluate --output-dir outputs\roi_ablation\02_stage4_aligned
```

The Stage 4 profile shipped with the older `20261111` benchmark has different
config and Stage 3 selection hashes from the current frozen `20261117` inputs;
each model-specific run creates its own provenance-matched cost profile using
only the disjoint calibration split (SSD under `02_controlled/`, YOLO under
`02_yolo26n/`). Neither run recalibrates or selects parameters on the
held-out candidate split.

Run the matching YOLO26n Stage 02 experiment into its own model-specific root
(the default is `outputs/roi_ablation/02_yolo26n`):

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase calibrate --model yolo26n
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase cache --scope smoke --model yolo26n --smoke-videos 3
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase smoke --model yolo26n --smoke-videos 3
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase cache --scope full --model yolo26n
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase evaluate --model yolo26n
.\.venv\Scripts\python.exe -m experiments.roi_ablation.pair_eval_subset --model yolo26n
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase evaluate-subset --model yolo26n --subset-manifest experiments\roi_ablation\subsets\yolo26n_ca_pair_eval.json
```

The YOLO target subset is selected from its own full-run CA frame log and will
generally not contain exactly 800 frames. Preserve and report it separately
from the original SSD-derived 800-frame target subset.

Methods are `FULL`, `NONE`, `OVERLAP`, `FCG`, `CA`, `FULL-TECH`, and native-scale
PaD. SSD evaluates `PAD-150`, `PAD-192`, and `PAD-256`; YOLO evaluates
`PAD-160`, `PAD-192`, and `PAD-256` because 150 is not stride-32 aligned.
Canvas sizes are pixels in the shared 320x320 preprocessed model-input plane;
tiles are not resized. `PAD-160` is the nearest larger stride-aligned variant
to PaD's paper-default 150; 192 and 256 are predeclared alternatives. The
FocusChip adaptation uses the fixed parameters above. Full-frame fallback
reuses the identical cached full-frame detections and measured full inference
latency; offline cache generation is excluded from method latency.

The `cache/` output contains checksummed full-frame detections, the immutable
Stage 4-aligned tracker ROI cache, and provenance. `smoke/` and `evaluation/` contain per-frame
method detections/logs, summaries, geometry comparisons, and absolute/relative
comparisons against FULL and NONE. The full report separates all frames,
calibration, final-candidate, and shared non-forced-ROI slices.

The completed Stage 02 run and its limitations are summarized in
[`STAGE02_RESULTS.md`](STAGE02_RESULTS.md).

## Model-specific CA pair-evaluation target sets

The full 5,064-frame manifest remains primary for both models. Each model also
has a separate conditional target set selected from its own full-run CA frame
log (`cost_candidate_evaluations > 0`); target-set sizes may differ. The SSD
target manifest contains 800 frames: 4,177 source frames had at most one
candidate ROI, 887 had at least two, and 87 of those were periodic keyframes
where merging was skipped. The SSD targets span 128 videos. Both model-specific
target sets are diagnostic slices conditioned on their respective baseline CA
runs, not independent samples; do not use either for tuning or treat their
metrics as paired unless frame IDs match.

Create and evaluate the SSD target manifest from the frozen `02_ca_speedup`
run:

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.pair_eval_subset
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage02_runner --phase evaluate-subset --subset-manifest experiments\roi_ablation\subsets\ca_pair_eval_800.json --output-dir outputs\roi_ablation\02_ca_speedup
```

SSD subset results are written to
`outputs/roi_ablation/02_ca_speedup/evaluation_subset_ca_pair_eval_800/`;
the runner refuses to overwrite an existing result. Its Stage 02 method
evaluation uses frozen full-stream ROI history, and its conditional FPS does
not include upstream sequence-context processing. The YOLO manifest and
evaluation use the same commands in the model-specific section above. In Stage
03 onward, never skip non-target frames: each configuration must process full
sequences with its own state, then report its model-specific target frames as a
separate slice. Always report full-set and target-set results separately.

## Stage 03 stateful end-to-end comparison

Stage 03 runs each organization method with its own sequential ROI-formation
state. It processes complete video sequences from the same 5,064-frame manifest,
resets trackers at video boundaries, and reports full-stream results alongside
the model-specific CA pair-evaluation target slice. It reuses the completed
model-specific Stage 02 full-detection cache, calibrated cost profile, frozen
model/checkpoint, and evaluator. The Stage 02 shared ROI cache is not used to
form proposals.

The matrix is one shared FULL baseline plus eight organization methods under
both STATIC and SORT formation (17 configurations per model). STATIC uses the
frozen confidence and model-scaled padding with no association or hold-last.
SORT uses the same confidence and padding plus `max_age=10`, `min_hits=3`,
`iou_threshold=0.3`, `hold_last_for_frames=3`, and `min_roi_size=2`; the
existing SORT wrapper associates detections class-agnostically. Interpret the
STATIC-vs-SORT contrast as this complete policy difference.

First run a one-video smoke for both models. It processes all frames belonging
to the first source-manifest video for every configuration and writes to
separate directories:

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage03_runner --model yolo26n --scope smoke --smoke-videos 1
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage03_runner --model roi_ssd_mobilenet --scope smoke --smoke-videos 1
```

Inspect each smoke run's `summary.csv`, `summary.json`, and
`frames\*.jsonl`. Then run the full experiment manually, preferably one model
at a time on the same machine to avoid competing for CPU:

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage03_runner --model yolo26n --scope full
.\.venv\Scripts\python.exe -m experiments.roi_ablation.stage03_runner --model roi_ssd_mobilenet --scope full
```

Default Stage 02 roots are `outputs\roi_ablation\02_yolo26n` and
`outputs\roi_ablation\02_ca_speedup`; override with `--stage02-root` only if
the completed run is stored elsewhere. The runner requires that root's frozen
cost profile, full-detection cache and metadata, validated Stage 02 CA log, and
the corresponding model-specific target manifest. Full results are written
under `outputs\roi_ablation\03_end_to_end\<model>\full\`; smoke outputs go under
the matching `smoke_1_videos` directory. Output directories are immutable:
the runner refuses to overwrite a non-empty directory, so use a new
`--output-dir` for a fresh run.

Each full run processes all 5,064 source frames for each of 17 configurations;
do not use smoke results as final measurements. Per-frame logs and aggregate
tables include tracker/ROI details, detector-call accounting, GT segment
coverage, component timings, full/calibration/final-candidate/non-forced-ROI
slices, and the model-specific target slices. Target metrics are conditional
on each model's Stage 02 CA run and are not independent samples. Ground-truth
trajectory identity metrics are unavailable because labels do not contain GT
track IDs. PaD-paper-faithful, full AutoFocus, and an additional backbone are
not run; the reasons are recorded in the run metadata.

The completed Stage 03 analysis and full-stream/target-slice tables are in
[`STAGE03_RESULTS.md`](STAGE03_RESULTS.md).

## Existing baseline evidence

`final_experiments/pilot_windows/pipeline_smoke_summary.csv` contains the
existing 20-frame FF/SEG/CA/FULL-TECH smoke for YOLO26n and
ROI-SSD-MobileNetV3. It is diagnostic evidence only and does not validate PaD
or FocusChip. `visualize.py` uses saved detections from that smoke for an
illustration; it does not treat the smoke subset as a new evaluation set.

## Checks

Run focused geometry tests:

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.roi_ablation.tests.test_roi_methods experiments.roi_ablation.tests.test_stage02_runner
```

Generate synthetic and real-frame method overlays without overwriting prior
visuals:

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.visualize
```
