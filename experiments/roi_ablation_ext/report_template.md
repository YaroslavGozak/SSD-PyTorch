# ROI-merger ablation: MOT17 and VisDrone-VID with COCO-trained YOLO26 on CPU — full technical record

> **Purpose of this file.** Self-contained source material for writing a thesis/paper section. It contains the
> experimental design, every method definition and parameter, dataset statistics, calibration evidence, all
> evaluation numbers, known caveats, and where each raw file lives. Tables are generated from the CSV/JSON files in
> `data/`; the narrative and the few figures quoted from logs (marked "(log)") were typed by hand.
> Generated: {{GENERATED}}. Repo commit the code was based on: `{{COMMIT}}` (the working tree had uncommitted changes:
> the whole `experiments/roi_ablation_ext/`, `dataset/mot17.py`, `dataset/visdrone_vid.py`; no commits were made during the study).
>
> **Status at time of writing (read this first).**
> * MOT17 (phases 0–6): complete. **The primary results (§7.2–7.5, 7.8, A.1) use the fast CA / FULL-TECH implementation with every method timed in its own process**
>   (48 runs: 12 profile × padding points × methods OVERLAP, FCG, CA, FULL-TECH; FULL is cache-derived). NONE, PAD and PADP were not re-run (the fast merger does not affect them); their numbers
>   come from the original evaluation session (§7.6, which also keeps the superseded reference-merger CA / FULL-TECH rows for provenance).
> * **Timing-protocol finding (2026-12-16, §7.9).** Multi-method runs (`open_loop run --methods A B …`) time the methods one after another inside the same per-frame loop; on identical tensor shapes the method that runs
>   second is up to ≈ 35 % faster (VisDrone L1344). **Speed-ups from shared-loop runs depend on method order and are biased** (mAP is not affected). Both datasets have now been re-measured with one process per method:
>   MOT17 (§7.2) and VisDrone (§8.3). The earlier shared-loop MOT17 numbers (e.g. FULL-TECH 1.52× at L1920 pad 12) are kept only for comparison (§7.2, §7.9); in isolation FULL-TECH is 1.24× there. Cause (§7.9.1): oneDNN primitive-cache thrashing with many distinct crop shapes; with `ONEDNN_PRIMITIVE_CACHE_CAPACITY` enlarged and the shapes pre-warmed, VisDrone L1344 pad 17 reaches CA 1.35× / FCG 1.41× (default 0.98× / 1.03×); shape bucketing is not needed. Headline tables keep the default configuration.
> * VisDrone-VID (phase 7): data audit, reader, profiles, cost models, calibration sweeps, calibration comparison runs (reference merger for FULL-TECH, §8.2)
>   and the fast-merger comparison with isolated processes incl. OVERLAP, CA and PADP (§8.3) are done (yolo26n, six classes). Operating points are **not frozen** and **no evaluation-scope run exists**.
>   Open decisions: model (yolo26n vs yolo26m), class set, operating points (§11). Planned extended study: see §11.

## 0. File index

| Path (relative to this folder) | Content |
|---|---|
| `REPORT.md` | this file |
| `data/mot17/manifest_meta.json` | MOT17 split, GT policy, per-sequence statistics |
| `data/mot17/selection_L{320,640,1920}.json` | frozen operating points (confidence, paddings) per profile |
| `data/mot17/cost/cost_profile_L*.json`, `cost_raw_L*.csv` | affine cost-model fits, validation, raw timings |
| `data/mot17/calibration_sweeps/L*/sweep_*.{csv,json}` | calibration sweeps (NONE vs FULL: coverage, mAP, pixels per conf × padding) |
| `data/mot17/preprocessing_check/L{320,640}/` | stretch / letterbox / squash comparison and decision |
| `data/mot17/evaluation_table_iso.csv` | **primary** headline table: every method timed in its own process (profile × padding × {FULL, OVERLAP, FCG, CA, FULL-TECH}, 60 rows; FULL cache-derived); `source_run` names the run directory (`iso_*`, `_r2` / `_r3` = clean re-measurement); `shared_loop_speed_vs_full` is the order-biased shared-loop speed for comparison |
| `data/mot17/evaluation_table_fast.csv` | shared-loop fast-merger table (order-biased speeds; mAP identical to the isolated table): same layout, `source_run` = `fast_*` run |
| `data/mot17/evaluation_table.csv` | original-session table (144 rows; CA/FULL-TECH rows = superseded reference merger; NONE/PAD/PADP rows valid) |
| `data/mot17/substitutions_iso.txt`, `substitutions_fast.txt`, `substitutions.txt` | which methods were replaced by clean re-measurements (sleep/stall outliers) |
| `data/mot17/logs/` | console logs of the evaluation runs (`11_isolated_evaluation.log`, `12_rerun_iso_tails*.log`, `10_isolated_check.log`, `08_fast_evaluation.log`, `09_rerun_tails.log`, …) |
| `data/mot17/evaluation_runs_long.csv` | every evaluation run flattened (`run_kind` = `eval` original session / `fast` shared-loop fast-merger runs / `iso` one process per method; `superseded_by_rerun` marks rows replaced by a clean re-measurement; `iso_rev` 0 / 2 / 3 = original / `_r2` / `_r3`): methods × slices (`all`, `non_forced_roi`, `seq:*`, `camera:*`) × all metrics + per-frame timing breakdown (`roi_formation_ms_per_frame`, …) |
| `data/mot17/calibration_runs_long.csv` | same for the calibration comparison runs (`cmp_*`) |
| `data/mot17/analysis/` | §7.8 (isolated runs, primary): `ANALYSIS.md`, retention tables (`retention_calibration_selected.csv`, `retention_posthoc_evaluation.csv`), `run_level_dependencies.csv`, `binned_speedup_dependencies.csv`, `spearman_speedup_vs_covariates.csv`, `tau_over_A_full.csv`, figures `speedup_vs_*.png`, `measured_vs_predicted_speedup.png` (the 5 MB per-frame `per_frame_dependencies.csv.gz` stays in `outputs/roi_ablation_ext/mot17/analysis_iso/`); `data/mot17/analysis_shared_loop/` = the same analysis on the shared-loop runs (order-biased) |
| `data/order_effect_diagnostics.csv` | §7.9: shared-loop vs own-process timing of identical segments (VisDrone L1344 pad 17; MOT17 L1920 pad 12) |
| `data/visdrone/isolated_comparison_table.csv` | **primary VisDrone comparison (§8.3)**: profile × padding × {OVERLAP, FCG, CA, FULL-TECH, PADP-×3} × slice (`all`, `seq:*`), each method timed in its own process; also shared-loop and reference-merger speed columns; `isolated_comparison_substitutions.txt` lists clean re-measurements |
| `data/visdrone/shared_loop_comparison_table.csv` | the same comparison timed in one shared per-frame loop (order-biased; §8.3) |
| `data/visdrone/logs/` | console logs: `fast_cmp.log`, `fast_cmp_rerun_tails.log`, `iso_cmp.log`, `order_test.log` |
| `data/mot17/fast_merger_estimate.csv` | replay estimate of CA/FULL-TECH with the fast merger (made before the measured re-run; compared in §7.4) |
| `data/visdrone/manifest_meta.json`, `audit.json`, `camera_motion.json` | VisDrone split, GT policy, per-sequence statistics, camera-motion estimate |
| `data/visdrone/cost/`, `calibration_sweeps/` | as for MOT17 |
| `data/visdrone/calibration_runs_long.csv` | calibration comparison runs (FULL, FULL-TECH, FCG, PADP-*; with per-class AP50) |
| `data/visdrone/yolo26m_full_probe_long.csv`, `yolo26m_class_policy_probe.json` | yolo26m FULL probe and offline class-policy what-if |
| `code_reference/` | study code (`profiles.py`, `evaluation.py`, `fast_merger.py`, …) and the frozen method implementations (`*_frozen.py`) for exact method definitions |

Per-frame JSONL files (thousands of rows each), detection/ROI caches and videos are **not** copied; they live under `outputs/roi_ablation_ext/`
(`mot17/L*/evaluation/runs/*/<method>_frames.jsonl`, `…/cache/`, `mot17/merger_videos/`, `*/gt_videos/`).

## 1. Research question and design

**Question.** Which way of turning per-frame candidate ROIs (derived from the previous frame's detections) into detector inputs gives the best
latency/accuracy trade-off on CPU, for a modern one-stage detector (COCO-trained YOLO26n) on dense small-object video (MOT17 pedestrians, VisDrone UAV traffic/people)?
The ablation compares *ROI-formation methods* ("mergers") with everything else (detector, ROI source, resolution, evaluation) held fixed.

**Open-loop protocol.** The tracker consumes *full-frame* detections only, so the ROIs for frame *t* are derived from the full-frame detections
of frame *t−1* (cached once). Every method therefore sees the **identical candidate ROIs** on every frame (checked per frame with an ROI-input hash), and
detection errors of one method never feed back into the next frame's ROIs. Every `KEY_FRAME_INTERVAL = 10`-th frame (`frame_index % 10 == 0`) is a forced full-frame frame
(`periodic_keyframe`) and frames with no candidate ROIs are forced full-frame (`no_segments`); forced frames use the cached full-frame result for *all* ROI methods.
The tracker is `StaticPaddingTracker`: the ROI for the next frame is each detection with confidence ≥ the operational confidence, expanded by a fixed padding (pixels in model-input space, scaled to the frame) in every direction, no temporal hold (`hold_last_for_frames = 0`).
Ground truth is never used to generate ROIs (`ground_truth_used_for_roi_generation: false` in all cache metadata).

**Pipeline per frame (method ≠ FULL).** candidate ROIs (frame space) → model-input space → *method-specific formation* (merge / chips / pack / cost-aware merge)
→ crop each segment from the already-resized input tensor (a view, snapped **up** to the 32-px network stride, capped at the tensor size) → one detector forward per segment (or one for the packed canvas)
→ map detections back → NMS (IoU 0.45) across segments → confidence floor 0.01.

## 2. Experimental setup

### 2.1 Hardware / software
* CPU only: Intel Core i9-9900KF @ 3.60 GHz (8 physical / 16 logical cores), Windows 11 Enterprise 10.0.26300, Python 3.12.10, PyTorch 2.12.0+cpu, Ultralytics 8.4.60, OpenCV 4.10.0.
* PyTorch intra-op threads 8, inter-op threads 1, OpenCV threads 1. All detector inputs are converted to `channels_last` (the dataset tensors already are; NCHW inputs ran ≈ 30 % slower and an early cost profile/run set made with NCHW synthetic inputs was discarded, §10).
* Timing is wall-clock (`time.perf_counter`) per frame, batch size 1, `torch.inference_mode()`, with an untimed warm-up (2 forward passes) on every profiled shape before each run. The machine must be idle and awake during runs (one MOT17 L1920 NONE run was contaminated by a machine-sleep gap and re-measured, §10).
* **Latency definitions.** *End-to-end* per frame = ROI formation + packing + pre-processing + detector inference (incl. Ultralytics post-processing at conf 0.01) + detection post-processing (remap, NMS, threshold). FULL = the cached full-frame inference + post-processing time of that frame (measured once during the full-frame cache build under the same conditions). *Inference-only* numbers (no formation/packing) are available as separate per-frame columns (`inference_ms_per_frame`, `roi_formation_ms_per_frame`, `packing_…`, `preprocessing_…`, `postprocess_…`) in the `*_runs_long.csv` files. Mean latency is the headline; medians and p95 are also stored.
* **speed vs FULL = mean FULL latency / mean method latency** (> 1 means faster than full-frame). **Pixel ratio** = Σ(segment tensor pixels) / (full-frame input pixels) (> 1 means more pixels than a full frame).

### 2.2 Detector
* Ultralytics **YOLO26n** (`yolo26n.pt`, 5,544,453 B, SHA-256 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`, AGPL-3.0, from `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt`), trained on COCO (80 classes) at 640 px with Ultralytics 8.3.222 — **no training on MOT17/VisDrone** (zero-shot transfer).
* NMS-free head; inference confidence floor 0.01, NMS IoU 0.45 when merging detections from several segments, max 200 detections, input float32 in [0,1] RGB without mean/std. Input H and W must be multiples of 32.
* MOT17: only COCO `person` (id 0 → project label 1). VisDrone: six project labels from COCO ids `{0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck}` → labels `{1,…,6}`.
* Probe only (VisDrone calibration, FULL only): `yolo26m.pt` (44,255,705 B, SHA-256 `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7`).

### 2.3 Metrics
* **mAP50 / mAP50:95 / recall50** from `tools/infer.py::compute_map` on detections pooled over the evaluated frames.
* **Ignore-region handling** (`evaluation.py::evaluate_with_ignores`): detections are first matched against the *real* GT; only unmatched detections that overlap an ignore region are dropped — ignore boxes cannot "steal" matches in crowds, and they are not false negatives. VisDrone has class-less ignore regions (`ANY_CLASS`) that apply to detections of every class.
* **rel mAP50** = method mAP50 / FULL mAP50 on the same frames; **seq min/max** = range of this ratio over sequences.
* **GT coverage** (`gt_full_coverage`, `gt_90_percent_coverage`) = fraction of scored GT boxes fully (resp. ≥ 90 %) inside one used segment (fallback frames count as full-frame segments). **Fallback rate** = frames that ended in any fallback reason (forced + method-driven).
* Frame stride: MOT17 evaluation uses every 2nd frame per sequence (`_stride2`: 2,069 of 4,137 frames); calibration sweeps and comparison runs use stride 4 (VisDrone comparison runs: 160 frames; the full-frame caches cover all 638 calibration frames).
* Tracking metrics (HOTA/IDF1) are out of scope.

## 3. Methods (ROI formation / "mergers")

All methods receive the same candidate ROIs (tracker boxes + padding, clipped to the frame, sorted by (y1, x1, y2, x2)) in model-input coordinates.
Source: `code_reference/roi_methods_frozen.py`, `stage02_runner_frozen.py`, `run_pilot_frozen.py`.

### 3.1 FULL (baseline)
One full-frame forward on the resized input (`model_input_hw`). Latency/detections come from the full-frame cache.

### 3.2 NONE
Every candidate ROI is its own crop (no merging) → one forward per ROI. Shows the cost of not merging; calibration: 3–40× the pixels of a full frame on VisDrone.

### 3.3 OVERLAP
Merges only **overlapping** ROI rectangles (`merge_overlapping_boxes`); one crop per merged group. Pure geometry; controlled baseline.

### 3.4 FCG (FocusChips-style generator, AutoFocus-inspired)
ROIs are rasterised into a coarse priority map; chips are the bounding boxes of connected components of the dilated map:
`cell_size = 16` px (model space), `threshold = 0.5`, `dilation_size = 3` (3×3), `min_chip_cells = 16` (each chip at least 16×16 cells = 256×256 px, centred and clipped), 8-connectivity, overlapping chips merged.
It is *not* AutoFocus's learned FocusPixel predictor — the map is rasterised from the shared ROI proposals (stated in the code docstring).

### 3.5 PAD-<canvas> (Pack-and-Detect style, tracker-padded ROIs)
ROIs are packed (native resolution, **no resizing**) into **one square canvas** and the detector runs once on it (empty area = zero after normalisation, i.e. black); detections are mapped back through the tile table.
Packer (`pack_rois`): overlapping ROIs merged; equal-grid layouts with 1…n columns are tried, ROIs assigned to slots, each ROI greedily expanded (x then y) up to its slot size without overlapping others; the layout with the largest occupied area wins (ties → fewer columns). If nothing fits (`roi_does_not_fit_canvas`, `more_rois_than_canvas_pixels`) the frame **falls back to full-frame** (recorded). This is a controlled adaptation, *not* claimed paper-faithful (docstring).
Canvases (keep the original study's scale relative to the full input): MOT17 L320 160/192/256, L640 320/384/512, L1920 960/1152/1536; VisDrone L640 320/384/512, L960 480/576/768, L1344 672/800/1056. A canvas larger than the 16:9 full input (e.g. 256 at L320, 512 at L640, 1056 at VisDrone L1344) can cost more than a full frame.

### 3.6 PADP-<canvas> (PaD-paper variant)
Same packer, canvases and anchor interval as PAD-<canvas>, but the ROIs are the previous-frame detections ≥ confidence with **padding 0** (arXiv 1809.01701 §4 pads nothing; context only comes from the greedy expansion to the slot size). Differs from PAD only in the ROI input (`rois_c{conf}_p0` caches); hence identical across tracker paddings in the tables.

### 3.7 CA (cost-aware merger) and FULL-TECH
**Cost model.** Detector time for an H×W input: `T(H,W) = K + c·H·W` ms, fitted per profile (§5). The *effective shape* of a model-space rectangle is the crop the pipeline would really feed (ROI size snapped **up** to a multiple of 32, capped at the tensor size).
**CA** (`AffineCostMerger`): greedy agglomeration. For every pair of current segments compute the gain `T(A) + T(B) − T(bounding box of A∪B)` using effective shapes; repeatedly merge the pair with the largest positive gain until no pair has positive gain. Output = the final segments, one forward each. No fallback.
**FULL-TECH** = CA + **full-frame fallback**: `segment_cost = Σ T(effective_shape(segment))`; if `segment_cost ≥ T(full-frame input)` the frame runs full-frame instead (fallback reason `cost_prefers_full_frame`; the cached full-frame result is used and the time already spent deciding is still charged to the frame). Both pay their formation time.

**Two implementations produce the same segments:**
* *Reference (audit) implementation* — frozen `run_pilot.AffineCostMerger(record_decisions=True)` + `stage02._effective_shape`: re-scores **every pair at every merge iteration**, logs every decision, and builds each effective shape through NumPy ROI conversion + `convert_crop_to_input_tensor`. Decision time grows ~quadratically with the number of candidate ROIs (§9).
* **Fast implementation — now the primary and only one** (`code_reference/fast_merger.py`, `fast_shape.py`): closed-form effective shape (same arithmetic; verified equal on random rectangles for all profiles in `tests/test_fast_shape.py`) + the incremental max-gain queue (`record_decisions=False`; each pair is scored once, only pairs with the newly merged cluster are added). Installed only inside the fork via the `fast_ca_decision()` context manager, which patches `stage02._effective_shape` and `stage02.run_pilot.AffineCostMerger` for the duration of a run; the frozen files are untouched. Equality of the segments with the reference was tested on random ROI sets (`tests/test_fast_merger.py`), on a replay of 191 real VisDrone L1344 frames (191/191 identical) and, for MOT17, as equal segment counts on all replayed merger frames of the 24 cells (a count check, not a box-by-box check). In fast mode the per-pair decision log is empty, so `cost_candidate_evaluations` / `positive_cost_candidate_evaluations` read 0. Each run's `summary.json` carries `ca_implementation = fast_incremental_closed_form_shape_v1`; its absence means the reference implementation.

### 3.8 Fallback reasons recorded
`periodic_keyframe` (forced), `no_segments` (no candidate ROIs; forced), `empty_method_segments`, `cost_prefers_full_frame` (FULL-TECH), `pad_packing:<reason>` (PAD/PADP, e.g. `roi_does_not_fit_canvas`). Counts per run are in the `fallback_reasons` column (JSON string) of the long CSVs.

## 4. Datasets

### 4.1 MOT17 (pedestrians)
* Data: `E:\Datasets\MOT17\train`, FRCNN variant (images/GT identical across DPM/SDP/FRCNN). Split by sequence: calibration **MOT17-09, MOT17-10**; evaluation **MOT17-02, -04, -05, -11, -13** (4,137 frames; stride 2 → 2,069 evaluated).
* GT policy: scored = class 1 (pedestrian) with visibility ≥ 0.25. Ignore regions: classes 2/7/8/12 and pedestrians with visibility < 0.25. Other classes discarded. Boxes clipped to the frame, no 1-based offset. Evaluation slices `camera:static` / `camera:moving` use the MOT16/17 paper's sequence table (to be confirmed visually).

{{T:seq_mot17}}

* Model input per profile (`model_input_hw`, H×W): **L320** 192×320 (MOT17-05: 256×320); **L640** 352×640 (05: 480×640); **L1920** 1088×1920 (05: 480×640, never upscaled). Preprocessing: aspect-preserving resize with the short side snapped to a multiple of 32, no padding ("stretch"). A calibration check against letterbox and squash (`data/mot17/preprocessing_check/`) kept stretch (rule: letterbox must beat stretch by > 0.01 mAP50 pooled and on every sequence; L640 pooled gain letterbox−stretch +0.0058 → stretch). (log) pooled mAP50 stretch / letterbox / squash: L320 0.490 / 0.484 / 0.432; L640 0.700 / 0.706 / 0.663.

### 4.2 VisDrone2019-VID (UAV)
* Only the official **val** split is available locally (7 sequences). Original sizes: 1344×756 (086, 182), 1904×1071 (305, 339), 2688×1512 (137), 2720×1530 (117), 3840×2160 (268), all 16:9. To make calibration and evaluation sequences as alike as possible **every frame is downsampled to 1344×756** (`cv2.INTER_AREA`, lossless PNG copy at `E:\Datasets\VisDrone2019-VID-val-1344x756`; GT scaled then clipped when read).
* **Sequence 268 (4K, tiny objects: median box 12.9 px, 67 % < 16 px at 1344 wide) was dropped.**
* Split by sequence: calibration **uav0000182_00000_v, uav0000339_00001_v** (638 frames); evaluation **uav0000086_00000_v, uav0000117_02622_v, uav0000137_00458_v, uav0000305_00000_v** (1,230 frames).
* GT policy: pedestrian + people → `person`; bicycle; car + van → `car`; truck; bus; motor → `motorcycle`. Tricycle / awning-tricycle / others (categories 7, 8, 11) and official ignored regions (category 0 / score 0) → **class-less ignore regions**; occlusion ≥ 2 → ignore region *with* its class. The VisDrone `motor` box includes the rider, so COCO `motorcycle` detections match it poorly (AP50 0.05–0.18) — a label-space mismatch, not a merger effect.
* Camera labels are estimated from background shift (`camera_motion.json`, 5-frame step): 086 and 268 "static"; 117, 137, 182, 305, 339 "mixed". Frame rate assumed 30 fps (not stored).

{{T:seq_visdrone}}

Model input per profile: **L640** 352×640, **L960** 544×960, **L1344** 768×1344 (756 → 768).

## 5. Profiles, canvases, paddings, cost models

* Profile = model long side. The tracker-padding grid is in **model-input pixels**: the base grid `(4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 224)` defined at long side 320, scaled by long_side/320 so it covers the same fraction of the frame at every resolution. MOT17: L320 ×1, L640 ×2, L1920 ×6. VisDrone: L640 ×2 (8…448), L960 ×3 (12, 24, 36, 48, 72, 96, 144, 192, 288, 384, 480, 672), L1344 ×4.2 (17, 34, 50, 67, 101, 134, 202, 269, 403, 538, 672, 941). The original ImageNet-VID-scale grid was too coarse for MOT17, so small values (4…16) were added.
* Cost-model shapes per profile are in `code_reference/profiles.py` (14–18 shapes: squares up to the largest canvas, strips, half frames, the full-frame input). Each shape: 3 warm-ups + 25 (MOT17) / 15 (VisDrone) repetitions; affine least-squares fit; validated on an independent randomised-order pass (7 repetitions per shape). Timing boundary = detector forward including Ultralytics post-processing at conf 0.01; the input is a sample frame (MOT17-09 / VisDrone seq 182 first frame) resized to each shape.

{{T:cost}}

Reading: R² 0.94–0.99; relative prediction error is large only for the smallest shapes (fixed overhead K dominates; worst case VisDrone L960 64×64: +79 %) and ≤ ≈ 6 % at the largest shapes. In the VisDrone L1344 profile the 1056×1056 PAD canvas (median 92 ms) costs more than the full-frame input.

## 6. Calibration and operating-point selection

Rule (no tuning on evaluation sequences): the evaluation scope *refuses to run* without an immutable `selection.json` (written by `open_loop write-selection`) and accepts only its confidence and paddings.

### 6.1 MOT17
* The first sweep showed that the original padding grid makes the ROI union cover 50–98 % of a MOT17 frame (pedestrians are tiny), so ROI methods degenerate; a v1 gate-rule selection was archived as `superseded_v1_degenerate`. The sweep was re-run as a full grid (3 operational confidences × 12 paddings, FULL + NONE) with **no automatic selection**; the user chose **conf 0.10** and, per profile, four paddings (the smallest added at half the previous smallest at the user's request): **L320: 8, 16, 32, 64; L640: 16, 32, 64, 128; L1920: 12, 24, 48, 96** (model-input px). See `data/mot17/selection_L*.json` and `calibration_sweeps/`.
* The native L1920 profile (1920×1088; MOT17-05 capped at 640×480) was added after seeing that only the native resolution leaves room for savings.

### 6.2 VisDrone (calibration sweep; conf 0.10 rows shown, all confidences in `data/visdrone/calibration_sweeps/`)
Eligibility rule in the sweep tables: coverage of detectable GT ≥ 0.98 **and** NONE/FULL mAP ratio ≥ 0.95. Eligible paddings first appear at 96–128 (L640), 192–288 (L960), 202 (L1344), where the ROI union already covers 69–97 % of the frame and NONE costs 3–40× the pixels of a full frame. FULL calibration mAP50 (yolo26n, six classes): 0.207 / 0.320 / 0.378 at L640 / L960 / L1344. Sweep wall time ≈ 17 h (NONE crops dominate).

{{T:sweep_visdrone}}

*Proposal (not frozen, no `selection.json` written):* conf 0.10; paddings L640 {24, 48, 96, 192}, L960 {24, 72, 144, 288}, L1344 {34, 67, 134, 269}.

## 7. Results — MOT17 evaluation (conf 0.10, stride 2, 2,069 frames, yolo26n, person only)

Primary numbers = **fast CA / FULL-TECH** (`ca_implementation = fast_incremental_closed_form_shape_v1`) with **one process per method**: runs `L*/evaluation/runs/iso_c0.10_p{P}_stride2_{overlap,fcg,ca,full_tech}`
(wrapper `run_isolated_evaluation.py`; 48 runs, 12 profile × padding points × 4 methods; ≈ 3 h of compute). FULL is cache-derived (below). The earlier shared-loop runs `fast_c0.10_p{P}_stride2` (all methods in one per-frame loop) are kept as an order-biased comparison; mAP50 is bit-identical between the two protocols in every cell (same segments), only timings differ.
Stall handling: all 48 runs were scanned for frames with inference time > 3× the run's median per-forward time and > 0.3 s (or total latency > 0.5 s and > 5× median). Five L1920 runs contained such frames (FCG pad 12: 1, pad 24: 14, pad 48: 56, pad 96: 1; CA pad 48: 10) and were re-measured in clean `_r2` runs (`12_rerun_iso_tails.py`); the CA pad-48 `_r2` run was itself disturbed (a 7 s frozen frame in MOT17-11 and 26 stall frames, 56 min wall time) and was measured a third time as `_r3` (0 stall frames; mean 128.4 ms vs 128.8 ms in the original run). The substituted runs are listed in `data/mot17/substitutions_iso.txt`; the long CSV keeps all runs (`iso_rev`, `superseded_by_rerun`). L640 and L320 runs had no stall frames.

> **Noise:** single cells carry run-to-run timing noise of a few percent (the PADP rows of VisDrone §8.3, whose shapes are fixed, drifted by 1–6 % SD); the MOT17 matrix was not repeated, so differences below ≈ 0.1× between cells or methods should not be interpreted.

### 7.1 FULL baselines
FULL mAP50: L320 0.402, L640 0.624, L1920 0.820; mean latency 17.1 / 30.0 / 138.9 ms (medians 16.4 / 29.8 / 161.5 ms; at L1920 the median is above the mean, presumably because the small MOT17-05 input (640×480) pulls the mean down). **The FULL numbers (accuracy and timing) are taken from the full-frame detection cache built before the method runs (identical in the original and the fast re-run); they are not re-timed inside each run.** Speed-ups are therefore ratios of a cache-time FULL latency to a run-time method latency, with the usual run-to-run drift of a single CPU machine.

### 7.2 Headline matrix (fast merger, one process per method)
Cells: `rel mAP50 / speed vs FULL (pixel ratio)`; speed = FULL mean latency / method mean latency (end-to-end per frame, including ROI formation).

{{T:mot17_matrix}}

**Speed vs FULL: own process / shared loop** (the shared-loop value is the order-biased number of the earlier runs; mean difference own − shared over the 12 points: OVERLAP +0.05×, FCG +0.07×, CA +0.06×, FULL-TECH −0.06×; FULL-TECH at L1920 −0.23× on average, i.e. 1.24 / 1.20 / 1.23 / 1.20× instead of 1.52 / 1.48 / 1.51 / 1.26×; per-cell range −0.28 … +0.21×).

{{T:mot17_iso_vs_shared}}

### 7.3 Findings (measured, fast merger, one process per method)
* **L1920 (native) is the only profile with a gain at ≥ 0.97 rel mAP50 for all methods.** FULL-TECH 1.24 / 1.20 / 1.23 / 1.20× at pad 12 / 24 / 48 / 96 with rel mAP50 0.972 / 0.975 / 0.979 / 0.993 (median-latency speed-up 1.54 / 1.48 / 1.45 / 1.35×); CA 1.22 / 1.27 / 1.08 / 1.14× (rel 0.972 / 0.975 / 0.975 / 0.980); FCG 1.17 / 1.19 / 1.16 / 1.10× at rel 0.989–0.998 (the most accurate method); OVERLAP 1.10 / 1.16 / 1.20 / 1.22× (rel 0.961 at pad 12, 0.976 / 0.989 / 0.999 at larger paddings). Averaged over the four paddings the four methods are within 0.06× of each other (FULL-TECH 1.22, CA 1.18, OVERLAP 1.17, FCG 1.16×). The median-latency speed-ups are larger than the mean-latency ones at L1920 because the FULL median (161.5 ms) is above its mean (138.9 ms, §7.1).
* **FULL-TECH versus CA (isolated): no systematic difference.** FULL-TECH − CA in speed-up is −0.04 / −0.05 / −0.02 / −0.02 (L320), −0.03 / 0.00 / 0.00 / −0.07 (L640) and +0.02 / −0.06 / +0.15 / +0.06 (L1920) at the four paddings of each profile, although FULL-TECH picks full-frame on 11 / 13 / 20 / 41 % of the L1920 frames, 18 / 25 / 45 / 73 % (L640) and 24 / 29 / 39 / 69 % (L320) (CA 0–1 %). The segment area is the same (pixel ratio 0.40 / 0.44 / 0.51 / 0.64 for CA, 0.40 / 0.44 / 0.52 / 0.67 for FULL-TECH at L1920) and accuracy is identical or within 0.014 rel mAP50. At L1920 pad 48 CA is 1.08× against 1.23× for FULL-TECH and below its neighbours (1.27 / 1.14×); the original run and the clean re-measurement agree (mean 128.8 vs 128.4 ms), so this dip is reproducible rather than a stall. **The earlier statement that FULL-TECH clearly beats CA (shared loop: 1.52 vs 1.21× at pad 12) came from the position effect of §7.9, not from the fallback.**
* **L640:** CA 1.17 / 1.00 / 1.01 / 1.07×, FULL-TECH 1.14 / 1.00 / 1.01 / 1.00× (pad 16 / 32 / 64 / 128; rel mAP50 0.969–0.999); FCG 1.08 / 0.86 / 0.99 / 0.98× (rel ≥ 0.990; the 0.86× at pad 32 sits far below its neighbours; no stall frames were found in that run, so it is either a real feature of the chips at that padding or unexplained noise); OVERLAP 0.68–0.91× (rel 0.843 at pad 16). Only the smallest padding gives a clear gain; at larger paddings the methods are at break-even.
* **L320:** CA 1.23 / 1.18 / 1.09 / 1.03×, FULL-TECH 1.20 / 1.14 / 1.07 / 1.01× (pad 8 / 16 / 32 / 64) but rel mAP50 only 0.894 / 0.926 / 0.963 / 0.989; FCG 1.10 / 1.12 / 1.11 / 1.01× at rel ≥ 0.994, the only method at L320 with a gain and ≥ 99 % retention; OVERLAP 0.66–0.99× (rel 0.717 at pad 8). The gains of CA / FULL-TECH come at an accuracy price at the small paddings.
* Compared with the reference (audit-mode) merger, the fast implementation raised FULL-TECH from 1.03–1.08× to 1.20–1.24× at L1920 (isolated; 1.26–1.52× in the shared-loop runs) and from 0.89–0.94× to 1.00–1.14× at L640 (§7.4). Segments and accuracy are identical: mAP50 of OVERLAP, FCG, CA and FULL-TECH is bit-identical between the original and the fast runs in all 12 points (max abs difference 0); only decision time (and run-to-run timing noise) changed.
* **Per-sequence behaviour (L1920, ranges over the four paddings; Appendix A.1):** the dense **MOT17-04** (≈ 38 scored pedestrians per frame, 525 evaluated frames) is slower than FULL for every method (OVERLAP 0.78–1.03×, FCG 0.89–0.95×, CA 0.75–0.87×, FULL-TECH 0.84–0.93×). The sparse **MOT17-13** (375 frames) gains the most: FULL-TECH 1.88–2.44×, CA 1.86–2.45×, OVERLAP 1.77–2.08×, FCG 1.48–1.92×; MOT17-02 (300 frames): FULL-TECH 1.50–1.64×, CA 1.32–1.65×, FCG 1.38–1.48×; MOT17-11 (450 frames): FULL-TECH 1.12–1.27×, CA 1.12–1.31×; MOT17-05 (419 frames, 640×480 input) is at or below break-even (FULL-TECH 0.94–0.98×, CA 0.96–1.09×, OVERLAP 0.74–1.03×). The overall mean speed-up is therefore driven by the mix of sparse and dense sequences; at L640 FULL-TECH exceeds 1.2× only on MOT17-13 (up to 1.49×) and MOT17-02 (up to 1.30×), at L320 on MOT17-13 (up to 1.48×), MOT17-02 (1.34×) and MOT17-11 (1.21×).

### 7.4 Measured vs replay estimate
The replay estimate (`estimate_fast_merger.py`, §7.7) was computed *before* the re-run: for every recorded evaluation frame where the merger ran, the cached candidate ROIs were replayed through the fast merger (best of 2 timings, in isolation) and the recorded formation time was replaced (`estimated = recorded_total − recorded_formation + fast_formation`). The table compares the speed of the reference run, the estimate and the measured fast run. The first two formation columns are means over the *merger frames* (2,064 of the 2,069 evaluated frames), the last is the mean over all evaluated frames, so the three are comparable.

> The "measured" column of this table comes from the shared-loop fast runs (order-biased, §7.9); the isolated measurements are in §7.2. In isolation FULL-TECH at L1920 is 1.24 / 1.20 / 1.23 / 1.20× (estimate 1.50 / 1.46 / 1.37 / 1.30×), so the replay estimate was optimistic by up to 0.3× there: it did not include the first-use effect of §7.9.

{{T:fast_vs_estimate}}

The estimate predicted the measured FULL-TECH speed-up at L1920 within ≈ 0.14× (estimated 1.50 / 1.46 / 1.37 / 1.30× vs shared-loop measured 1.52 / 1.48 / 1.51 / 1.26×; isolated 1.24 / 1.20 / 1.23 / 1.20×); CA, L640 and L320 estimates were likewise within ≈ 0.1× in most cells (largest gap: CA at L1920 pad 48, 1.11× estimated vs 1.30× measured). The measured in-pipeline formation time is ≈ 1.1–1.4× the isolated replay time (e.g. L1920 FULL-TECH 4.6 vs 3.6 ms, L640 0.88 vs 0.68 ms, L320 0.29 vs 0.22 ms), i.e. the replay was slightly optimistic about decision time; the estimate errors in speed-up are dominated by inference/fallback timing differences, not by the merger.

### 7.5 Where the time goes (isolated runs, mean ms per frame over all evaluated frames)
`formation share` = ROI formation (merging / chips) / mean latency. Forced and fallback frames contribute full-frame inference without formation (FULL-TECH fallback frames do pay formation). `fallback frames` = share of frames with a recorded method fallback (excludes `periodic_keyframe` / `no_segments`).

{{T:mot17_breakdown}}

### 7.6 Original session (NONE, PAD, PADP valid; reference-merger CA / FULL-TECH superseded)
NONE, PAD-<canvas> and PADP-<canvas> were **not** re-run: they do not use the cost-aware merger, so their numbers from the original session stand (their FULL is the same cache-derived baseline). Reference-merger CA and FULL-TECH rows (decision time inflated; `ca_implementation` absent in their `summary.json`) are kept for provenance only. L1920 pad 48 NONE is the clean re-measurement `eval_c0.10_p48_stride2_rerun_none` (machine-sleep contamination, §10).

{{T:mot17_matrix_ref}}

Findings (original session):
* NONE is 2–7× slower than FULL (speed 0.14–0.46×) with rel mAP 0.56–0.93 (L320/L640) and 0.77–0.80 (L1920): many tiny crops and context loss. OVERLAP is cheap but loses accuracy at small paddings (rel 0.72–0.96 at L320/L640 small pads). FCG keeps accuracy (rel ≥ 0.989) but its chips cover 0.55–0.98 of the full-frame pixels.
* PAD with tracker-padded ROIs mostly falls back to full-frame (`roi_does_not_fit_canvas`; see `fallback_frame_rate` in `evaluation_table.csv`), which is why its speed is ≈ 1.0× with rel mAP 0.89–1.00. PADP (paper-style, unpadded ROIs) loses accuracy at every canvas (rel mAP 0.79–0.90 at L320, 0.90–0.95 at L640, 0.97–0.975 at L1920) with ≈ 0.7–1.06× speed.
* Reference-merger CA / FULL-TECH: best FULL-TECH 0.99–1.08× at L1920 (rel 0.972–0.993), CA 0.80–0.91×; formation ≈ 38 ms per merger frame at L1920, 4–5 ms at L640, ≈ 1.3 ms at L320 (§9).

### 7.7 Replay estimate of the fast merger (historical; superseded by §7.4 measurements)
{{T:fast_estimate}}

### 7.8 Accuracy-retention operating points and speed-up dependencies (fast-merger runs, one process per method, evaluation split)
Produced by `analyze_mot17_dependencies.py` (read-only post-hoc analysis of the runs above; outputs in `data/mot17/analysis/`, figures `speedup_vs_*.png`). It adds no new measurements. Timings come from the isolated runs (`--source iso`; the same analysis on the order-biased shared-loop runs is in `data/mot17/analysis_shared_loop/` and led to the same qualitative conclusions, with larger FULL-TECH speed-ups at L1920). Definitions: `rel mAP50` = method mAP50 / FULL mAP50 on the same frames; `speed` = FULL mean latency / method mean latency (end to end, including formation; FULL latency is cache-derived, §7.1); thresholds 95 / 98 / 99 % of FULL mAP50.

**Retention A — padding chosen on calibration.** Rule: the smallest operating padding (of the four frozen evaluation paddings) whose *calibration* rel mAP50 reaches the threshold; the table then reports that padding's evaluation numbers and whether the threshold actually holds on the evaluation split. Only FCG and FULL-TECH have calibration comparison runs (OVERLAP and CA were never run on the calibration sequences; FULL-TECH calibration used the reference merger, so its accuracy is valid but its timing is not used). Calibration = MOT17-09 + 10 at stride 4 (L320, L640) and stride 8 (L1920). `–` = no padding reaches the threshold on calibration.

{{T:ret_a}}

Calibration retention was optimistic: the threshold failed on evaluation in 6 of the 16 selected cells (accuracy columns are identical to the shared-loop analysis because mAP does not depend on the timing protocol; e.g. L1920 FULL-TECH calibration rel 0.998 at pad 12 versus 0.972 on evaluation; L640 FULL-TECH 0.988 versus 0.969). With two calibration sequences, one of them at stride 8 for L1920, retention estimates are noisy; the 95 % criterion transferred in every cell except L320 FULL-TECH (0.957 → 0.926); the 98 / 99 % criteria failed for FULL-TECH in 4 of its 5 selected cells (only L320 pad 64 held) and for FCG once (L1920 at 99 %: 0.989). Speed-ups at the selected paddings where the threshold held on evaluation (isolated): FCG 1.10× (L320 pad 8, ≥ 95 / 98 %), 1.08× (L640 pad 16, ≥ 95 / 98 / 99 %), 1.18× (L1920 pad 12, ≥ 95 / 98 %); FULL-TECH 1.14× (L640 pad 16, ≥ 95 %), 1.24× (L1920 pad 12, ≥ 95 %), 1.01× (L320 pad 64, ≥ 98 %).

**Retention B — post hoc on the evaluation split (descriptive upper bound, not a protocol).** For each profile and method: the padding with the highest mean speed-up whose evaluation rel mAP50 reaches the threshold (four paddings per profile only; `–` = none). This uses evaluation accuracy to select, so it must not be reported as a selected operating point.

{{T:ret_b}}

Reading of B (isolated timings): at L1920 every method has a padding with ≥ 95 % retention and 1.19–1.27× speed-up (CA 1.27× at pad 24, FULL-TECH 1.24× at pad 12, OVERLAP 1.23× at pad 96, FCG 1.19× at pad 24); at ≥ 98 / 99 % OVERLAP 1.23× (pad 96, rel 0.999), FULL-TECH 1.20× (pad 96, rel 0.993) and FCG 1.19× remain, while CA has no padding at ≥ 98 % (its best rel mAP50 is 0.980, just below the threshold after rounding). At L640 CA 1.17×, FULL-TECH 1.14× and FCG 1.08× (all pad 16) are faster than FULL at ≥ 95 %; at ≥ 98 / 99 % FCG keeps 1.08×, CA 1.07× (pad 128) and FULL-TECH 1.01× (pad 64); OVERLAP is slower than FULL at every threshold (0.88–0.91×). At L320 FCG (1.12×, pad 16, rel 0.995) is the only method faster than FULL at ≥ 99 %; at ≥ 95 % CA 1.09× and FULL-TECH 1.07× (pad 32), at ≥ 98 % CA 1.03× and FULL-TECH 1.01× (pad 64), no OVERLAP point is faster than FULL.

**Dependency of the speed-up on structural quantities.** Frame-level bins use only non-forced frames (forced frames reuse the cached full-frame result for every method); speed in a bin = Σ FULL latency / Σ method latency over the frames in the bin; bins with fewer than 30 frames are dropped. Covariates per frame: candidate ROIs (tracker boxes after padding), ROI-union fraction (candidate boxes rasterised on a 1/4-scale grid, union area / frame area), segment area fraction (executed tensor pixels / full-frame input pixels), network runs (executed forwards), formation share (formation time / that frame's method latency). Figures: `speedup_vs_candidates.png`, `speedup_vs_union_frac.png`, `speedup_vs_seg_area_frac.png`, `speedup_vs_forwards.png`, `speedup_vs_formation_share.png` (binned, per profile); `speedup_vs_formation_share_runs.png`, `measured_vs_predicted_speedup.png`, `speedup_vs_tau_over_A_full.png` (one point per profile × padding × sequence × method); numbers in `binned_speedup_dependencies.csv`, `run_level_dependencies.csv`.

* **Segment area (and the ROI-union fraction that determines it) is the dominant driver.** At L1920 (non-forced frames) FULL-TECH's speed-up falls from 2.50× (executed pixels < 20 % of the full frame) through 1.67× (20–40 %), 1.12× (40–60 %), 0.92× (60–80 %) to 0.89× (80–99 %); CA 2.48 / 1.63 / 1.09 / 0.89 / 0.83×, FCG 2.48 / 1.56 / 1.26 / 1.01 / 0.92×, OVERLAP 2.05 / 1.29 / 1.05 / 0.98 / 0.96×; frames that run the full-frame input (area ≥ 0.99) are at 0.95–1.00×. In ROI-union bins FULL-TECH is 2.56× (union < 10 %), 1.89× (10–20 %), 1.17× / 1.08× (20–30 / 30–40 %), ≈ 1.03× (40–65 %) and ≤ 0.99× above 65 %. At L320 and L640 the same ordering holds but the maximum gain is 1.8–1.9× (pixels < 20 %: CA 1.81 / 1.82×, FULL-TECH 1.83 / 1.86×), and beyond 60 % executed pixels the speed-up is ≤ 1.2× (L320) and ≤ 1.1× (L640). Run-level Spearman correlations of speed-up with segment-area fraction are −0.66 … −0.95 for CA / FULL-TECH across the three profiles (L320 −0.92 / −0.95, L640 −0.66 / −0.87, L1920 −0.86 / −0.86; pooled −0.75 / −0.82) and −0.89 for FCG and −0.81 for OVERLAP at L1920 (table below).
* **Number of candidate ROIs is a weak, indirect predictor.** Binned curves are not monotone at L1920 (FULL-TECH 2.14× for 0–5 candidates, 1.33–1.57× for 5–30 with a maximum at 20–30, 1.05× for 30–40, 0.87× for 40+), and run-level correlations are |ρ| ≤ 0.37 except CA (−0.57) and FULL-TECH (−0.47) at L640. Candidates matter through the area they cover and the merging work they cost, not by themselves; they are also confounded with padding and sequence (MOT17-04 has the most pedestrians and the worst speed-ups).
* **Network runs per frame:** OVERLAP is penalised sharply by many runs at the small inputs (L320: 1.15× with one run, 0.77 / 0.60 / 0.48 / 0.37 / 0.29× with 2 / 3 / 4 / 5–6 / 7+ runs; L640: 0.99 / 0.80 / 0.72 / 0.63 / 0.48 / 0.36×), because each run pays the fixed cost K ≈ 8.5–10 ms; at L1920 the optimum is 2–4 runs (1.36 / 1.36 / 1.31×) and only 7+ runs falls below FULL (0.92×). For CA / FULL-TECH at L1920 the best frames have 1–2 runs (CA 1.40 / 1.57×, FULL-TECH 1.18 / 1.63×) and the gain falls to ≈ 1.3× at 3 runs and ≤ 1.0× from 4 runs on (CA 0.89 / 0.83 / 0.79×, FULL-TECH 0.98 / 0.87 / 0.78× at 4 / 5–6 / 7+). For FULL-TECH the run-level correlation with the *mean* number of runs is positive at L320 / L640 (+0.92 / +0.84) because the mean also counts forced and fallback frames (one full-frame run); we do not interpret it as causal.
* **Formation share does not predict speed-up.** Formation is 0.2–0.9 % of frame latency for OVERLAP / FCG and 1.4–3.8 % for CA / FULL-TECH (run level, all frames); pooled Spearman ρ ∈ [−0.12, +0.14] for all four methods. In the binned plot at L1920 frames with a formation share of 4 % or more have CA / FULL-TECH speed-ups of 0.96–1.10× against 1.32–1.44× below 4 %, but such frames plausibly are those with many candidates and large segments (we did not separate the two), so share and speed-up are confounded; the cost of formation is bounded in any case: even at 5 % it can remove at most about 5 percentage points of speed-up, which is much smaller than the effect of segment area.
* **Cost-model prediction.** Using T = K + c·H·W over the executed tensor shapes (inference only, no formation, no other overhead), the predicted speed-up is close to the measured one: measured / predicted has median 0.94 (CA), 0.98 (FCG), 0.93 (FULL-TECH), 0.93 (OVERLAP) over the 12 profile × padding points (means 0.90 / 0.94 / 0.89 / 0.95; range 0.68–1.13; the shared-loop runs gave 0.86–0.93 for the medians). The residual includes formation (≈ 1–4 % for CA / FULL-TECH), per-run Python / memory overhead and postprocessing; we did not isolate which overhead term causes the rest, and with single measurements per cell the ratios of ±0.1 are within noise. The model clearly over-predicts only at the highest predicted gains (predicted 1.5–1.8×, measured 1.1–1.25×, all at L1920; `measured_vs_predicted_speedup.png`), where the fixed per-run and non-inference costs weigh most.

**τ / A_full.** τ = K / c (pixels) from the affine cost fit and A_full = full-frame input area (pixels) of the profile (`MOT17-05` has a smaller input at every profile, hence its own row). A single-forward ideal speed-up with segment area fraction a is S = (τ/A_full + 1) / (τ/A_full + a), so the possible gain shrinks as τ/A_full grows (fixed cost dominates). VisDrone rows come from the cost fits of §5 (no VisDrone merger run exists yet).

{{T:tau_table}}

Observed here: τ is roughly constant on this CPU and network (79,393 – 123,266 px for MOT17, 126,543 – 196,680 px for VisDrone), while A_full spans 61,440 – 2,088,960 px, so across profiles τ/A_full is determined mainly by the input size: 1.29 (L320) → 0.55 (L640) → 0.054 (L1920) on MOT17, with FULL-TECH's mean speed-up over the 20 sequence × padding runs 1.13 → 1.06 → 1.36× and best-padding aggregate 1.20 / 1.14 / 1.24× (L320 at rel mAP50 0.894; isolated timings). The trend is the one the model predicts for the L1920 gain, but it is not monotone in τ/A_full between L320 and L640, and the L1920 aggregate is only 0.04× above the L320 one at their best paddings. MOT17-05 at L1920 (τ/A_full 0.37 because its frame is small) has FULL-TECH gain 0.94–0.98×, no gain, in the direction the model predicts. Pooled over the 60 profile × padding × sequence runs, Spearman ρ between speed-up and τ/A_full is −0.39 (OVERLAP), +0.02 (FCG), −0.04 (CA), −0.03 (FULL-TECH); the correlation is weak because within a profile the variation from padding and sequence (segment area) is larger than the variation between profiles. In `speedup_vs_tau_over_A_full.png` the ideal curves for segment area 0.4 and 0.7 of A_full are references only; see the figure for how the runs scatter around them. Whether τ/A_full transfers across networks (yolo26m), resolutions or platforms is **not tested**: only yolo26n on this CPU has been fitted. The earlier hypothesis that VisDrone L1344 (τ/A_full 0.186) would be in the region where gains are possible was tested in §8.3 (isolated, fast merger, calibration scope): CA / FULL-TECH average 0.89× over nine paddings there (best single cell ≈ 1.09×), L640 0.98–0.99× and L960 0.93–0.94×, so τ/A_full alone does not predict the gain; on MOT17 the segment area (set by scene density and padding) was the determining quantity, and a VisDrone segment-area analysis has not been done.

**Spearman correlations of speed-up with each covariate** (run level: profile × padding × sequence, n = 20 per profile / method, 60 pooled; means over non-forced frames where relevant; `τ/A_full` only meaningful pooled).

{{T:spearman}}

Caveats: correlations are descriptive (small n, covariates strongly interrelated and driven by padding and sequence; no causal claim); binned speed-ups pool frames from different sequences with different weights; timings come from single isolated runs per cell (no repeats); retention was evaluated at four paddings per profile only (2–3 paddings with a tuned grid were not run); the L1920 calibration comparison used stride 8 instead of 4.

### 7.9 Timing-protocol check: shared per-frame loop vs one process per method
`open_loop run --methods A B …` executes, for each frame, method A then method B on the same input. The study runs used this to share the full-frame cache and ROI cache.
Observation: on identical tensor shapes (CA and FULL-TECH build identical segments on 98.8 % of VisDrone L1344 pad-17 frames) the method that runs second has a lower
inference time per forwarded frame. Swapping the order swaps the effect, and each method run alone in its own process takes the slow ("first") time:

{{T:order_effect}}

* VisDrone L1344 pad 17: inference per forwarded frame 72–75 ms when run first or alone, 47–54 ms when run second after the same shapes (≈ −35 %); the second-position value is roughly what the cost model predicts (K + c·H·W over the executed shapes ≈ 58 ms per frame at 1.5 runs and 0.51 area), the first-position value is ≈ 15–20 ms higher.
* MOT17 L1920 pad 12: shared loop → own process: OVERLAP 1.01× → 1.10×, FCG 1.12× → 1.31×, CA 1.21× → 1.22×, FULL-TECH 1.52× → 1.24× (mAP50 identical). With own processes CA and FULL-TECH are within 2 % (FULL-TECH's measured gain over CA in §7.3 was mostly this position effect, not only the full-frame fallback), and FCG is the fastest method at this point. The full matrix is in §7.2. At L640 / L320 the shared-loop difference between CA and FULL-TECH on identical shapes was only 1–4 % (per-frame check; Appendix not tabulated).
* Cause: **not per-shape first use; most likely oneDNN primitive-cache thrashing** (tested in §7.9.1). Consequence: the cost model T = K + c·H·W (fitted on repeated fixed shapes) describes the warm case; a stream with many distinct crop shapes pays extra under the default cache setting.
* Which numbers are affected: every speed / latency of runs with several methods in one loop (§7.2–7.8, Appendix A, §8.2 and the §9 decision-overhead comparison). Not affected: mAP / recall, candidate counts, segment areas, forwards, fallback shares, and the PADP rows (fixed canvas shape, same position each time: their speed is stable across paddings, §8.3). FULL latency is cache-derived from a fixed-shape full-frame run (always warm), which is the realistic cost of FULL.
* **Done (2026-12-16): the MOT17 matrix was re-measured with one process per method (§7.2; 48 runs, ≈ 3 h plus 5 stall re-measurements).** Own-process minus shared-loop speed-up, mean over the 12 profile × padding points: OVERLAP +0.05×, FCG +0.07×, CA +0.06×, FULL-TECH −0.06× (per-cell range −0.28 … +0.21×); by profile FULL-TECH −0.23× at L1920 (the largest shift; it is the last method in the shared loop and follows CA on identical segments), ≈ 0.0 to +0.05× at L640 / L320; CA +0.13× at L320. The sign of the shift therefore varies with method and position, so there is no single correction factor; only the isolated protocol is used for the headline numbers.

#### 7.9.1 Shape-bucketing and primitive-cache test (2026-12-16; VisDrone L1344, pad 17, calibration scope)
Idea tested: rounding segment shapes up to a coarse grid (64 / 128 / 256 instead of the model stride 32) leaves few distinct shapes, which could be pre-warmed once so that no forward pays a first-use cost. Implementation: `shape_bucketing.py` (the frozen runner is not edited; inside the fork `stage02._model_roi_grid` is replaced, so both the crop snapping and the merger's cost query use the coarse grid); `run_shape_bucketing_e2e.py`, `summarize_shape_bucketing.py`; data in `data/shape_bucketing/`.

*Step 1 — detector-only replay of the recorded CA crop sequence (243 forwards, 167 distinct shapes; the same real frame is cropped to each shape; one process per condition, CPU otherwise idle).*
* **First use per shape is not the main cost.** Native shapes, pass 1 / 2 / 3 over the same sequence: 48.7 / 46.0 / 49.2 ms per forward (pass 2 and 3 see only known shapes). A scan of 247 stride-32 shapes shows time is mostly K + c·pixels (K = 31.3 ms, c = 6.7·10⁻⁵ ms/px, R² = 0.875); shapes whose sides are multiples of 64 are only ≈ 2 % below that fit and others ≈ 3 % above, so a "friendly shape" effect is small.
* **Identical consecutive shapes are cheap.** Imitating a shared loop (run each frame's shapes, then the same shapes again) reproduces the order effect: first block 47.9 ms, second block 31.4 ms per forward (−34 %).
* **The 1024-entry primitive cache explains both.** oneDNN keeps convolution primitives in a cache of 1024 entries by default; 167+ distinct shapes with many layers each do not fit, so a primitive is re-created whenever a shape comes back after other shapes (the second method on the same frame re-hits what was just created). Setting `ONEDNN_PRIMITIVE_CACHE_CAPACITY=200000` removes the effect without any change of shapes (inferred from timing; cache hit counters were not inspected). Paired, interleaved replay (all shape sets pre-warmed, six rounds in rotated order within one process; ratios taken inside each round):

{{T:sb_replay}}

With the default cache, bucketing is faster than native shapes despite 6–42 % more pixels (it shrinks the set of shapes). With the large cache native shapes are fastest (30.5 ms, ≈ the warm cost model) and a coarse grid only adds pixels (+12 % time at 128, +27 % at 256). The frame-twice test with the large cache gives 41.8 ms (first block, 167 shapes seen for the first time) and 29.6 ms (second block).

*Step 2 — end-to-end, one process per run, 160 frames, same 4 methods; cells = speed vs FULL (inference ms per forward, rel mAP50). Pre-warm = untimed forward of every shape the grid can produce (1008 shapes for the 32 grid, 66 for 128: ≈ 1.5 min extra wall time per process for 32).*

{{T:sb_e2e}}

* **Large cache + pre-warmed native shapes (`bcpw`) is the best condition:** FCG 1.41×, CA 1.35×, FULL-TECH 1.19× against 1.03 / 0.98 / 0.97× in the default configuration (`base`, which reproduces the isolated runs of §8.3). OVERLAP stays slower than FULL (0.77× → 0.91×; 1045 small forwards).
* **A large cache alone (`bc`) hardly helps** (1.04 / 1.02 / 1.06×): every distinct shape is created once during the 160 frames (167 first uses in 241 forwards).
* **Bucketing under the default cache (`g128`) helps (1.18 / 1.14 / 1.14×)**, but costs +11–16 % pixels, and on top of a large cache (`bcg128`, 1.27 / 1.23 / 1.26×) it is not better than native shapes (`bcpw`, 1.41 / 1.35 / 1.19×). The merger prices the larger shapes consistently (CA uses 235 instead of 241 forwards).
* **Accuracy is unchanged** at the native grid (identical detections: rel mAP50 identical across `base`/`bc`/`bcpw`) and within 0.004 for FCG / CA / FULL-TECH at the 128 grid; OVERLAP loses 0.019 at the 128 grid (0.930 → 0.911).
* **Verdict:** shape bucketing is not needed; the lever is the primitive-cache capacity (an environment variable read at process start) plus a one-off pre-warm of the shapes the deployed grid can produce. This changes how §8.3 reads: "no merger speeds up VisDrone" holds for the default cache setting with cold shapes; at this one point CA / FCG reach 1.35 / 1.41× when the detector is configured and warmed accordingly.
* **Limits:** one point (L1344, pad 17), one run per cell (differences below ≈ 0.1× are not interpreted; FULL-TECH 1.19× vs CA 1.35× in `bcpw` comes from 36.4 vs 31.9 ms per forward on identical segments and is unreplicated); calibration scope; no memory measurement of the large cache; FULL latency is the cache-derived value from a fixed-shape (always warm) run and was not re-measured with the large cache; MOT17 not repeated (its shapes repeat more: 925 distinct in 6240 forwards at L1920 pad 12, which is why its order effect was smaller). The study headline tables keep the default configuration.


## 8. Results — VisDrone calibration (sequences 182 + 339, stride 4, yolo26n, six classes)

Calibration numbers (160 frames per run, two sequences, conf 0.10). §8.1–8.2: earlier `cmp_*` runs (FULL-TECH = reference merger, decision time inflated; shared-loop timing). §8.3: the fast-merger comparison with all five methods and PADP, timed with one process per method (**primary**).

### 8.1 FULL per class (AP50)
{{T:vd_full}}

Car is the strongest class, motorcycle the weakest (rider-in-box GT mismatch). Bus has no scored GT in the calibration sequences (the bus-only sequence 305 is in the evaluation split).

### 8.2 Method comparison (rel mAP50 / speed vs FULL)
{{T:vd_cmp}}

* **FCG** is the only method with consistent small gains at unchanged accuracy: best 1.11–1.16× at rel mAP 0.99–1.01 (L640 p96 1.16×; L960 p144 1.15×, p192 1.12×, and conf 0.20 p192 1.20×; L1344 p202 1.13×).
* **FULL-TECH (reference)** is mostly 0.45–0.85× at conf 0.10 because of decision time (≈ 1.05× at conf 0.20 with small paddings, but it loses 7–11 % mAP there).
* **PADP** gives up to ≈ 1.1–1.4× but its rel mAP is low: best canvas 0.72 / 0.85 / 0.91 (conf 0.10) and 0.63 / 0.74 / 0.84 (conf 0.20) at L640 / L960 / L1344 (worse canvases lose more), independent of padding.
* One cell (L960, conf 0.20, pad 48) shows FULL-TECH and FCG at 0.68× against 0.93–0.97× in neighbouring cells — likely a timing blip, not re-measured.

### 8.3 Fast-merger comparison incl. OVERLAP, CA and PADP (calibration scope, one process per method)
Runs: `visdrone/L*/calibration/runs/iso_c0.10_p{P}_stride4_{method}` (27 operating points × 7 methods = 189 single-method processes; script `run_visdrone_isolated_comparison.py`; summary `summarize_visdrone_isolated.py`), 160 frames per run, confidence 0.10, stride 4, sequences 182 + 339, yolo26n, six classes. CA / FULL-TECH use the fast implementation. FULL accuracy and latency are cache-derived (same for every run). Three runs with stall frames were re-measured (`*_r2`: L1344 pad 34 PADP-1056, pad 269 FCG and PADP-1056; list in `isolated_comparison_substitutions.txt`). The paddings are the same nine per profile as the earlier `cmp_*` runs (these are calibration points, **not** frozen operating points). A first pass with all methods in one shared loop (`fast_c0.10_p{P}_stride4`, five tail re-measurements) was done before the order effect was found; its numbers are kept in `shared_loop_comparison_table.csv` and shown for comparison only (§7.9).

Cells: `rel mAP50 / speed vs FULL`; speed = FULL mean latency / method mean latency (end to end, includes formation).

{{T:vd_iso_matrix}}

Summary over the nine paddings per profile (isolated = primary; shared loop and reference-merger `cmp_*` speeds for comparison):

{{T:vd_iso_vs_shared}}

Post hoc retention view (best isolated speed with rel mAP50 ≥ threshold, same calibration frames; descriptive only, selected on the data it is evaluated on):

{{T:vd_iso_retention}}

Findings:
* **No merger gives a reliable speed-up on VisDrone at any profile.** Per-profile mean speed over the nine paddings is 0.83–0.99× (L640), 0.87–0.96× (L960) and 0.89–0.99× (L1344) for OVERLAP / FCG / CA / FULL-TECH; the largest single values are 1.09× (CA, L960 pad 12), 1.08× (OVERLAP, L1344 pad 202) and 1.06× (OVERLAP, L640 pad 192) — within the repeat noise of this protocol (the PADP rows measure a fixed workload at nine times, and their speed varies with a standard deviation of 1–2.5 % at L640, 3–4 % at L960 and 4.5–6 % at L1344). With the retention thresholds the best case is ≤ 1.09× (CA, L960) and ≤ 1.08× (OVERLAP, L1344).
* **Accuracy is retained:** CA / FULL-TECH have rel mAP50 0.958–1.004 (L640; ≥ 0.98 for paddings ≥ 24), 0.979–1.012 (L960) and 1.000–1.033 (L1344) — equal or slightly above FULL at the larger scales; FCG 0.979–1.014; OVERLAP loses accuracy at small paddings (0.603 at L640 pad 8, 0.820 at L960 pad 12, 0.930 at L1344 pad 17) and is neutral from pad ≥ 96 / 72 / 50.
* **Why there is no gain:** VisDrone frames hold many small objects (mean 16 / 27 / 41 candidate ROIs per frame at L640 / L960 / L1344 versus 6 / 10 / 22 in MOT17), so merged segments cover 0.5–0.77 of the full-frame pixels at small paddings and ≈ 1.0 at large ones; with 1.2–1.5 forwards per frame at small paddings the cost model predicts up to ≈ 1.5× (inference only, e.g. L1344 pad 17: 0.51 area, 1.5 runs, τ/A_full = 0.19), but the measured isolated inference time of a segmented frame is ≈ 75 ms (L1344 pad 17; 47–54 ms when the shapes are already warm, §7.9) against 85 ms for FULL; formation adds 11–12 ms per frame for CA / FULL-TECH at L1344 (4.6 ms at L960, 1.6 ms at L640; versus ≈ 100 ms with the reference merger), and the primitive-cache penalty of varying crop shapes (§7.9.1; ≈ 15–20 ms per forward at this point) takes the rest. FULL-TECH's fallback to the full frame grows with padding (0.01 → 0.87 of the frames at L1344 pad 17 → 403), so it converges to FULL plus formation cost (0.91× at pad 403).
* **PADP** (paper-style unpadded ROIs; canvases fixed per profile) keeps its characteristic trade: the smallest canvas of each profile is ≈ 1.08–1.12× faster but loses accuracy (rel mAP50 0.720 / 0.845 / 0.908 at L640 / L960 / L1344), the middle canvas is ≈ FULL speed at 0.63–0.90 rel, the largest canvas is 0.74–0.78× at 0.58–0.80 rel. PADP's accuracy does not depend on padding (unpadded ROIs) and its speed is stable across paddings.
* **Shared-loop bias:** the shared-loop numbers of the same runs are higher for FULL-TECH (mean 1.01–1.09× vs 0.89–0.98× isolated) and lower or equal for OVERLAP / FCG, with differences up to ±0.27× per cell; FULL-TECH looked like the best method only because it ran after CA. CA vs FULL-TECH are equal within noise when isolated.
* **Comparison with the earlier reference-merger `cmp_*` results (§8.2):** FULL-TECH improves from 0.45–0.85× (reference merger, decision time) to ≈ 0.9–1.0× (fast merger, isolated); it is still not faster than FULL on this dataset.
* Sample size: 160 frames per run on two sequences with one camera type; per-sequence slices (`seq:*`) are in the CSV. These are calibration runs; no VisDrone evaluation-scope run exists.

## 9. CA / FULL-TECH decision-overhead analysis (why the reference merger lost time)

**Outcome (measured, MOT17 §7.2–7.5):** replacing the reference merger by the fast one (same segments, same accuracy) raised FULL-TECH at L1920 from 1.03–1.08× to 1.20–1.24× (isolated processes; 1.26–1.52× in the order-biased shared-loop runs) and CA from 0.80–0.91× to 1.08–1.27×; at L640 FULL-TECH from 0.89–0.94× to 1.00–1.14×. The analysis below, made on VisDrone calibration data and a MOT17 replay before the re-run, explains why.

* The cost model is accurate: predicted vs measured *segment* cost — L640 p64 24.1 vs 28.4 ms; L960 p96 42.7 vs 45.3; L1344 p67 65.8 vs 76.5; L1344 p202 78.6 vs 77.1 ms (within ≈ 15 %). Forward passes per frame ≈ 1.0–1.2, i.e. **not** many fixed-cost passes. (log)
* The loss is **decision time** (`roi_formation_s`). VisDrone L1344, conf 0.10, p67: FULL-TECH ROI frames cost 180 ms = 103 ms formation + 73 ms inference vs FULL 85 ms (mean FULL-TECH 178 ms vs FCG 80 ms). Formation grows ~quadratically with candidate ROIs: < 25 ROIs 15 ms; 25–35 → 37; 35–45 → 69; 45–55 → 134; > 55 → 283 ms (pair evaluations 1.6 k → 52 k per frame). Fallback frames pay formation *and* a full inference (L1344 p202: 58/160 fallbacks, 143 ms vs 85 ms). (log)
* Replay of 191 L1344 frames (mean 42 candidates, max 80): reference 115.6 ms mean (p95 418); fast shape + audit mode 63.9 ms; fast shape + incremental queue **10.5 ms** (p95 28.5, max 122); identical segments on 191/191 frames. With the original shape function the incremental mode saved only ≈ 15 % (shape construction dominated) — so both changes are needed. (log)
* Estimated FULL-TECH at VisDrone L1344 with the fast merger ≈ FULL speed (≈ 76 ms inference + ≈ 10 ms decision vs 85 ms), not 0.47×. Smoke test of the integrated fast path (VisDrone L1344 calibration, p67, conf 0.10, 54 frames): FULL 84.1 ms (mAP50 0.381), CA 111.4 ms (0.401), **FULL-TECH 78.5 ms (0.401) → 1.07×**; mean decision time ≈ 12–14 ms. (log)
* **Decision (user): the fast merger is the primary and only CA/FULL-TECH implementation; slower options are no longer compared.** The MOT17 evaluation has been re-measured accordingly (§7); VisDrone comparison runs (§8) still contain reference-merger FULL-TECH and have not been repeated.

## 10. Data-quality notes, superseded artifacts and caveats

* **NCHW timing bias (fixed 2026-12-12):** dataset tensors are `channels_last`; synthetic profiling inputs and crops were NCHW, inflating the cost profile (≈ 250 ms vs 168 ms for a full 1920×1088 frame) and ROI-method latency. Fixed in `detector.py`. Superseded: `cost/superseded_v1_noisy`, `cost/superseded_v2_nchw_input`, calibration `opcheck_*` runs (excluded from the long CSVs). Valid: current cost profiles and `cmp_*` runs.
* **Machine sleep:** the job halts when the machine sleeps (a keep-awake request via `SetThreadExecutionState` did not prevent the stalls in the fast re-run); one MOT17 L1920 pad-48 NONE frame took 11,909 s. Clean re-measure `eval_c0.10_p48_stride2_rerun_none` is substituted by `summarize_evaluation.py` (the long CSV keeps both, `rerun_of_method` column marks the re-measurement).
* **MOT17 v1 degenerate selection** (L320) archived under `superseded_v1_degenerate`.
* **VisDrone:** earlier full-resolution audit/manifest and a manifest including sequence 268 are kept only for provenance (`*_superseded_*`).
* **Reference vs fast merger:** CA/FULL-TECH numbers in §7.2–7.5 and Appendix A.1 are fast-merger (measured, one process per method). Reference-merger CA/FULL-TECH numbers remain only in §7.6, §8.2 (VisDrone calibration, FULL-TECH) and the original `eval_*` / `cmp_*` runs. The `fast_*` run directories (shared loop) were produced by `run_fast_evaluation.py`, the `iso_*` directories (one process per method) by `run_isolated_evaluation.py`; per-run `summary.json` carries `ca_implementation`.
* **FULL timing:** FULL accuracy and latency come from the full-frame cache (§7.1), not from re-timing inside each run. **Timing outliers:** isolated frames of 1–7 s (probable sleep/stall despite a keep-awake request) occurred in two fast points and were removed by re-measuring the affected methods (`*_rerun_tails`); the L320 pad-16 point had taken 460 min wall time. Other points had per-frame maxima < 0.4 s (checked against median × 20). The isolated MOT17 matrix (§7) had five stalled L1920 runs (FCG pad 12 / 24 / 48 / 96, CA pad 48; up to 7 s per frame); they were re-measured as `_r2`, and the CA pad-48 re-run was disturbed again (7 s frame, 56 min wall time) and measured a third time (`_r3`). The cause of such stalls (machine sleep, OS activity) is unknown; a keep-awake request was active.
* **Shared-loop timing bias (§7.9):** multi-method runs measure later methods faster on identical shapes. The headline speed tables (MOT17 §7.2–7.8, A.1; VisDrone §8.3) now come from isolated processes; shared-loop numbers remain only in the comparison columns / tables, in §7.4 (replay estimate vs measured), §7.6 (original session), §8.2 (VisDrone `cmp_*` runs) and the §9 decision-overhead comparison, and must be read as order-biased. Single cells of the isolated matrices were measured once; differences below ≈ 0.1× are not interpreted.
* **Anchor interval 10** for all methods (the PaD paper uses 5).
* **Open loop:** ROIs come from *full-frame* detections of frame t−1, i.e. optimistic ROI quality compared with a closed loop (the closed-loop phase was not run).
* **Sample sizes:** VisDrone comparison runs have 160 frames (stride 4, two sequences): speed/mAP differences of a few percent are within noise. MOT17 evaluation uses 2,069 frames/run.
* **Absolute accuracy:** the COCO detector is not adapted to either domain (VisDrone calibration mAP50 0.21–0.38; MOT17 person 0.40–0.82 depending on resolution), so *relative* numbers (rel mAP50, speed vs FULL) are the meaningful outputs. MOT17 uses FRCNN-variant images only.
* **Scope:** one CPU and thread configuration; no GPU results.

## 11. Pending decisions and remaining work

1. ~~Re-run CA/FULL-TECH with the fast merger on MOT17~~ — done (§7). ~~Same for VisDrone~~ — done (§8.3, calibration scope). ~~Re-measure the MOT17 matrix with one process per method~~ — done (§7.2, §7.8 recomputed). **Open (optional):** repeat the isolated matrix for noise estimates (e.g. the L640 FCG pad-32 cell, 0.86×), ~~test the shape-bucketing idea of §7.9~~ — done at VisDrone L1344 pad 17 (§7.9.1): bucketing is not needed, a large oneDNN primitive cache plus pre-warm is the lever; **open (optional):** repeat with the large cache + pre-warm on MOT17 L1920 and the other VisDrone points before changing headline numbers.
1b. **Extended-study proposal (user, not started):** datasets MOT17 and VisDrone; models yolo26n and yolo26m; MOT17 profiles L640 and L1920, VisDrone L640 and L1344; algorithms FULL, OVERLAP, FCG, CA, FULL-TECH; 2–3 paddings per profile chosen on calibration; accuracy-retention criteria 95 / 98 / 99 % of FULL mAP; analyses of speed-up against (i) number of candidate ROIs, (ii) fraction of the frame covered by the ROI union, (iii) total segment area after merging, (iv) number of network runs, (v) share of formation time in total time, (vi) τ/A_full (τ = K/c of the cost model, A_full = full-frame input area), which might generalise results across networks, resolutions and platforms (τ is in §5). **Status:** the retention tables and the six dependency analyses were done for MOT17 (yolo26n, three profiles, four paddings; isolated timings) in §7.8; yolo26m, a tuned 2–3-padding selection, and the dependency / retention analyses for VisDrone are still open (VisDrone has only calibration comparison runs, §8.3, and shows no speed-up to analyse).
1c. **ImageNet-VID sample** (`D:\Repositories\Other\imagenet_vid_yolo_sampled`, custom yolo26n weights `yolo26n_vid_3202`, mAP50 0.895 on its val) was audited (read-only; `outputs/roi_ablation_ext/imagenet_vid/00_audit/`): 508 val snippets × 10 contiguous frames, 16 image sizes (58 % of frames 1280×720), 1.75 objects/frame, median box 5.3 % of the frame area (64×54 px at a 320 input), 30 classes (27 present). **Leakage:** the train split contains 5,023 frames of the official-val videos; 353 val frames are verbatim in train and 502 of 508 val snippets share a video with train frames, so absolute accuracy there is optimistic. A phase 8 on this dataset was proposed but not started.
2. **VisDrone model / classes.** Probe (calibration, FULL, stride 4): yolo26m mAP50 0.371 / 0.424 / 0.437 at L640 / L960 / L1344 (latency 120 / 227 / 474 ms) vs yolo26n 0.207 / 0.320 / 0.378 (32 / 51 / 85 ms). Offline class-policy what-if (mAP50, six classes → person + car + truck scored, bicycle/motorcycle/bus GT turned into class-less ignore regions): yolo26n L640 / L960 / L1344 0.211 → 0.291, 0.320 → 0.418, 0.380 → 0.506; yolo26m 0.367 → 0.488, 0.419 → 0.592, 0.440 → 0.629 (`yolo26m_class_policy_probe.json`; policies `six`, `three_drop`, `three_ign`). Recommendation given: person + car + truck with yolo26m and a reduced design (yolo26m is 4–5.6× slower; the full yolo26n calibration sweep took ≈ 17 h); sequence 305 is bus-only (almost no scored GT under that policy). Alternative: yolo26m on MOT17. **Not decided.**
3. Freeze the VisDrone `selection.json` per profile, run the evaluation scope (methods × 3 profiles × 4 paddings), analyse (frame-weighted and macro-over-sequences headline; per-class and group metrics; per-sequence ranges), render VisDrone merger videos (the renderers are MOT17-specific).
4. Optional: closed-loop phase, sensitivity reports.
5. Side question: the ImageNet-VID ROI-SSD-MobileNet/VGG checkpoints cannot be reused without retraining — their heads have 31 outputs per anchor (30 classes + background), the standard ImageNet-VID classes contain no person and no truck (not tested; `label_spaces.py` lists 33 foreground classes including person, which does not match the 31-way head — unresolved).

## 12. Reproduction

* Environment: `.venv` (Python 3.12.10); tests: `.\.venv\Scripts\python.exe -m unittest discover -s experiments/roi_ablation_ext/tests -t .` (59 tests).
* CLI (in `experiments/roi_ablation_ext/`): `cost_profile.py --dataset {mot17,visdrone}`; `open_loop.py {build-full | derive-roi | run | write-selection} --dataset … --long-side … --scope {calibration,evaluation}`; `calibrate.py` (sweeps); `summarize_evaluation.py` (MOT17 table; `--prefix fast` for the fast-merger runs); `run_fast_evaluation.py` (the fast MOT17 matrix; shared loop), `run_isolated_evaluation.py` + `summarize_mot17_isolated.py` (MOT17, one process per method; stall re-runs `outputs/roi_ablation_ext/mot17/12_rerun_iso_tails.py`), `analyze_mot17_dependencies.py --source iso` (§7.8); `run_visdrone_fast_comparison.py` (VisDrone shared loop), `run_visdrone_isolated_comparison.py` + `summarize_visdrone_isolated.py` (VisDrone, one process per method), `order_effect_summary.py` (§7.9); diagnostic scripts in `outputs/roi_ablation_ext/visdrone/10_…12_*.py` and `mot17/10_isolated_check.py`; `estimate_fast_merger.py`; `build_report_bundle.py` (this bundle).
* Immutability: full-detection caches, ROI caches, `selection.json` and run directories are written exclusively and never overwritten; cache metadata stores SHA-256 of the manifest, full-detection cache and tracker-ROI cache. Frozen files (`experiments/roi_ablation/*`, `experiments/cpu_pilot/run_pilot.py`, `experiments/final_end_to_end_benchmark.py`, `tools/helpers/pipeline.py`, `model/model_adapters.py`, `tools/infer.py`, `dataset/yolo_imagenet_vid.py`) were not modified.

## Appendix A — additional tables

### A.1 MOT17 per-sequence results (evaluation, fast-merger runs, one process per method): `rel mAP50 / speed vs FULL`
{{T:mot17_perseq}}

### A.2 MOT17 calibration comparison runs (stride 4, conf 0.10; sequences 09 + 10; PADP columns are the three canvases in profile order)
{{T:mot17_cmp}}
