# Phase 0 audit: reuse vs. coupling for MOT17 / COCO-YOLO26n ROI ablation

Branch: `roi_formation_ablation_study`. Read-only audit; no existing file was modified.
Baseline: `python -m unittest discover -s experiments/roi_ablation/tests -t .` -> 53 tests OK
(pytest is not installed in `.venv`). The frozen VID dataset
(`D:\Repositories\Other\imagenet_vid_yolo_sampled`) and prior outputs
(`outputs/roi_ablation/02_yolo26n/{cache,smoke,evaluation}`) are present, so a
hash-based regression rerun is possible if a frozen file is ever touched.

## 1. Reusable as-is (import, do not copy)

| Component | Location | Notes |
|---|---|---|
| OVERLAP / FCG / PaD geometry, remap | `experiments/roi_ablation/roi_methods.py` | Pure geometry, detector-agnostic. |
| Per-method execution | `stage02_runner._process_method` | Takes `model, idx2label, image_tensor, full_row, roi_row, coefficients, nms_iou, model_name`. `model_name` is only used for `ROI_GRID` (pass `"yolo26n"` -> 32). Uses `stage4.QUALITY_CONFIDENCE` (0.01, same value we want). |
| Metrics helpers | `_geometry`, `_aggregate_geometry`, `_detection_geometry_shift`, `_gt_coverage`, `_evaluate_predictions`, `_effective_shape`, `_black_filled_packed_tensor`, `_scale_model_box(es)` | Pure. `_gt_coverage` must skip ignore boxes (see GT policy). |
| ROI formation/caching helpers | `_tracker_rois`, `_fallback_reason`, `_roi_input_hash`, `_infer_full_frame`, `_build_tracker`, `_tracker_parameters` | `_build_tracker` takes a `selection` dict + `model_input_hw`. |
| Cost model / merger | `run_pilot.AffineCostMerger`, `run_pilot._cost_ms` | Coefficients come from a profile dict. |
| Crop / NMS / coords | `tools/helpers/pipeline.py` | `convert_crop_to_input_tensor` slices the *already resized* tensor; needs tensor dims % 32 == 0. |
| Evaluator | `tools/infer.py::compute_map` | `difficult` flag already implements ignore semantics (matched -> neither TP nor FP; excluded from recall denominator). |
| Tracker | `tools/trackers/static_padding_tracker.py`, `sort_tracker.py` | |
| Target-subset logic | `pair_eval_subset.create_subset_document(enforce_frozen_counts=False)` | The 800-frame check is guarded by `model_name == roi_ssd_mobilenet and subset_id == SUBSET_ID`; verify in Phase 4. |
| Dataset transforms | `dataset/transforms/*` (via `YoloImageNetVidDataset`) | Need one additive transform: aspect-preserving resize to a stride-32-aligned HxW, no normalization. |

## 2. Hard-wired to the frozen ImageNet-VID setup (cannot be reused)

| Where | Coupling | Consequence |
|---|---|---|
| `stage02._load_inputs` | `SOURCE_MANIFEST`, `PILOT/FINAL_MANIFEST`, `stage4._validate_frozen_inputs`, 5064-frame check, VID SHA constants, `DEVICE_LABEL`, `HISTORICAL_COST_PROFILE`, frozen Stage 3 selection hashes | Replace entirely. |
| `stage02._load_model` -> `stage4._load_model_and_dataset` | Frozen checkpoint SHA + `FINAL_EXPERIMENTS_MANIFEST.md` lookup, `set(idx2label) == range(31)` | New profile loader (COCO weights SHA, person-only). |
| `run_pilot._load_model` | Reads `PILOT_DIR/configs/<model>.yaml`; YOLO class-name list must equal dataset classes | New loader; COCO has 80 names. |
| `stage02._manifest_dataset_indices`, `_build_caches` | `run_pilot._dataset_root(config)` reads `dataset_params.yolo_dataset_yaml`; `_dataset_indices` matches `dataset.images_info[i]["filename"]` | **Compat trick:** if the MOT17 dataset keeps `images_info[i]["filename"]` (absolute path) and the manifest has `image` relative to a `path:` root in a small `mot17.yaml`, these helpers work unchanged. |
| `_build_caches` | One square `model_input_hw` for the whole run; asserts tensor dims equal it | **Needs per-sequence input size** (1080p -> e.g. 352x640; MOT17-05 640x480 -> 480x640). |
| `stage02.PAD_CANVASES / YOLO_PAD_CANVASES / _methods_for_model` | Square canvases (160/192/256) sized for 320 | Profile-specific canvases for 640 (proposal: 320/384/512 = same fraction of input). |
| `run_pilot._profile_cost` | Module constant `CALIBRATION_SHAPES` (max 320x320); `stage4._profile_models` adds frozen provenance | Fork ~60 lines with profile-supplied shapes (add 640-class shapes, rectangular). |
| `stage02._run_modes` (~440 lines) | `_load_model`, `_manifest_dataset_indices`, `_methods_for_model`, `pilot_keys`-based slices (`calibration` / `final_candidate`), subset loader | Must be re-hosted; slices become per-sequence / camera / non-forced / CA-target. |
| `stage02.main` | `choices=SUPPORTED_MODELS`, default output dirs | New CLI. |
| `stage03_runner` | Imports `stage02` as a module; uses `stage02.stage4._read_stage3_selection`, VID target subset manifests | Same indirection problem; Phase 5. |
| Provenance | `implementation_sha256` records the hash of `stage02_runner.py`, `run_pilot.py`, `pipeline.py`, ... | Editing a frozen file silently breaks provenance equivalence of existing outputs. |
| `YoloImageNetVidDataset._build_images_info` | Drops frames with no labels; reads every image at init; infers video from filename | Do not reuse for MOT17. Subclass and set `images_info` from a manifest instead. |

## 3. Detector adapter (COCO, person only)

* `YoloV8Adapter` returns `labels = cls + 1`. With `idx2label = {0: background, 1: person, ...COCO 80}`,
  COCO `person` is already label 1. Non-person detections must be dropped (wrapper or optional
  `classes` kwarg; NMS-free YOLO26 head makes post-hoc filtering safe).
* `ultralytics 8.4.60` `LoadTensor` raises `ValueError` for tensors with H or W not divisible by 32
  (verified); raw forward fails with a concat shape mismatch. Failures are loud, not silent.
* Tensors are passed to `predict` without any letterboxing, so all resizing is our responsibility.

## 4. Decision

**Recommended: fork the orchestration into `experiments/roi_ablation_ext/`, import the pure functions,
leave every frozen file byte-identical** (no regression gate needed, provenance of existing outputs
stays valid).

* New code: profile (data + model + selection source), `Mot17Dataset` + manifest builder, cost
  profiling with explicit shapes, cache builder, run-modes loop (generic slices), CLI, renderer.
* Cost: ~one re-hosted copy of the `_run_modes` loop (~250 lines excluding imported helpers) and
  `_build_caches`/`_load_inputs` (~250 lines). Drift risk is managed by importing every pure helper.

Alternative (not recommended): add hook parameters to `stage02_runner.py`. Saves ~500 duplicated
lines but changes the file hash recorded in all existing provenance, and needs a rerun-and-diff gate
against `outputs/roi_ablation/02_yolo26n/smoke`.

## 5. Open items for later phases (not yet verified)

* `run_pilot._run_pipeline` / `run_padding_sweep` may be reusable for the conf/padding sweep via the
  compat trick above; they were only partially read.
* `pair_eval_subset.load_subset_document` behavior for non-VID IDs.
* Stage 03: whether `_load_target_ids` / `_slice_indices` can be driven by a new profile unchanged.
