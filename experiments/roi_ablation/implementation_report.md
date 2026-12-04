# ROI Ablation — Stage 01 report

## Status

Stage 01 is complete for source review, reusable geometry utilities, focused
tests, debug visualizations, and a short reproduction of the existing baseline.
The new PaD and FocusChip utilities have **not** been integrated into the
temporal inference runner and no alternative-method accuracy or latency result
is claimed. This is ready for Stage 02 integration; do not treat it as a
completed ablation.

## Reused components

| Existing component | Reuse in this work |
|---|---|
| `final_experiments/01_audit/val_manifest.jsonl` and `audit_report.md` | Canonical validation manifest and 5,064-frame / 508-video audit evidence; no replacement dataset was created. |
| `final_experiments/pilot_windows/pilot_manifest.txt` and frozen model configs | Used the existing 320-frame pilot definition and `yolo26n` config/checkpoint for a 20-frame FF/SEG/CA/FULL-TECH baseline rerun. |
| `tools/trackers/static_padding_tracker.py` | Reused to form proposals from previous-frame detections, including configured detector-space padding and frame clipping. |
| `tools/helpers/pipeline.py` | Existing crop inference and coordinate pipeline remains the future integration boundary; its `merge_detections_nms` is the tested class-wise global NMS after remapping. |
| `experiments/cpu_pilot/run_pilot.py` and `experiments/cpu_pilot/calibration.py` | Existing temporal runner, frozen operating point, cost profile, and baseline evaluation reused unchanged. |
| `tools/infer.py` evaluator | Remains the evaluator for later full controlled runs. |

## Source review and conformance

### Pack and Detect

Reviewed Kumar et al., *Pack and Detect: Fast Object Detection in Videos Using
Region-of-Interest Packing*, arXiv:1809.01701, §§4.1–4.2 and Fig. 5:
<https://arxiv.org/abs/1809.01701>.

The implementation accepts ROIs generated from previous-frame detections;
merges positive-area overlap components to enclosing boxes; expands context
greedily within non-overlap, frame, and slot limits; packs native-resolution
tiles; remaps tile detections to source coordinates; rejects detections that
cross tile boundaries; and returns explicit fallback reasons. The saved
metadata includes input/canvas shapes, tile shapes, per-axis object scale,
context padding, tile count, and fallback reason. The pre-existing tracker
records the initial detector-space padding used to form proposals.

The paper does not fully specify the Fig. 5 layout/tie-breaking rules in its
text, and no author-maintained PaD implementation was found. Consequently,
`pack_rois` is explicitly a **controlled adaptation**, not paper-faithful PaD:
it searches deterministic equal-grid slot layouts and selects the feasible
layout retaining the most context area. It does not resize tiles. This avoids
claiming unspecified original behavior and is not suitable for reporting as an
exact reproduction.

### AutoFocus / FocusChip

Reviewed Najibi et al., *AutoFocus: Efficient Multi-Scale Inference*,
arXiv:1812.01600, §§4.1–4.3 and Algorithm 1:
<https://arxiv.org/abs/1812.01600>. The authors' implementation is in
[SNIPER](https://github.com/mahyarnajibi/SNIPER), including
`lib/chips/chips_inference.py`,
`lib/iterators/MNIteratorTestAutoFocus.py`, and
`configs/faster/sniper_res101_e2e_autofocus.yml`.

The original method uses learned FocusPixels, scale-specific thresholds,
dilation, connected components, minimum chip dimensions, overlap merging, and
multi-scale focus-stacking rules. Here the priority map is instead rasterized
from the shared ROI proposals at stride 16. The geometric steps are implemented
with fixed, documented controlled settings, but no FocusPixel model,
multi-scale detector, or focus-stacking is claimed. The separate
`overlap_only_chips` function is the overlap-only baseline.

## Validation

### Unit and syntax checks

Commands:

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.roi_ablation.tests.test_roi_methods
.\.venv\Scripts\python.exe -m py_compile experiments\roi_ablation\roi_methods.py experiments\roi_ablation\visualize.py experiments\roi_ablation\tests\test_roi_methods.py
```

Result: **21 tests passed**; all three modules compiled. Coverage includes
empty, nested, overlapping, touching, transitive, clipped, odd-aspect-ratio,
and many-ROI geometry; context expansion; FocusChip thresholds, dilation,
minimum sizes and coverage; successful and failed packing; no-resize
preservation; seam rejection; coordinate scaling; and global class-wise NMS.

### Visual checks

Generated under `outputs/roi_ablation/01_implementation_visuals/`:

- `real_frame_previous_detection_rois.jpg`
- `real_frame_focus_chips.jpg`
- `real_frame_priority_map.png`
- `real_frame_packed_canvas.jpg`
- `synthetic_roi_geometry.jpg`
- `synthetic_packed_canvas.jpg`
- `metadata.json`

The real illustration uses saved `yolo26n` FF operational detections from frame
67 of video `00007008` to form proposals shown on frame 68. It records
64 model-input pixels of tracker padding, one native-scale packed tile, one
generated FocusChip, and explicit context expansion. The synthetic example
merges three input ROIs into two and packs both without resizing. These are
debug illustrations from the existing smoke subset, **not** evaluation
evidence.

### Existing baseline reproduction

The existing pilot outputs were left untouched. A fresh output directory was
prepared, the frozen `yolo26n` calibration decision was reused, and a fresh CPU
cost profile was measured because the saved profile's recorded runtime
provenance did not match the current runner's runtime fields. The selected
checkpoint SHA-256 was verified as
`5a35043701d4dadd30319e72246f2e6f349688642b75885bdb4a36b294f66027`; the
fresh preparation metadata's checkpoint path was normalized to the runner's
locked path, which contains the same verified checkpoint bytes.

Commands:

```powershell
.\.venv\Scripts\python.exe -m experiments.cpu_pilot.prepare --output-dir outputs\roi_ablation\01_baseline_rerun --models yolo26n
.\.venv\Scripts\python.exe -m experiments.cpu_pilot.run_pilot --stage cost --models yolo26n --output-dir outputs\roi_ablation\01_baseline_rerun
.\.venv\Scripts\python.exe -m experiments.cpu_pilot.run_pilot --stage pipeline --max-frames 20 --no-debug --models yolo26n --output-dir outputs\roi_ablation\01_baseline_rerun
```

The rerun processed 20 frames per mode. Evaluation prediction hashes matched
the saved pilot exactly for FF, SEG, CA, and FULL-TECH; all mAP50 and mAP50:95
values also matched:

| Mode | mAP50 | mAP50:95 | Saved vs rerun predictions |
|---|---:|---:|---|
| FF | 1.0000 | 0.841020 | Exact hash match |
| SEG | 1.0000 | 0.839751 | Exact hash match |
| CA | 1.0000 | 0.844539 | Exact hash match |
| FULL-TECH | 1.0000 | 0.844539 | Exact hash match |

This confirms the existing baseline path still reproduces on this 20-frame
diagnostic. It does not validate the new ROI algorithms. Latencies are retained
in the raw CSVs but should not be interpreted as a controlled performance
comparison because the saved cost profile was rejected for runtime provenance
mismatch and freshly measured for this rerun.

## Changed and generated files

New implementation files:

- `experiments/roi_ablation/roi_methods.py`
- `experiments/roi_ablation/visualize.py`
- `experiments/roi_ablation/tests/test_roi_methods.py`
- `experiments/roi_ablation/README.md`
- `experiments/roi_ablation/implementation_report.md`
- package markers under `experiments/roi_ablation/`

Generated artifacts are confined to `outputs/roi_ablation/`. Existing pilot
results, checkpoints, and configuration snapshots were not modified. The
user-provided untracked `ai_docs/ablation_study/` directory was not edited.

## Issues and next stage

- The PaD tile layout is a controlled, deterministic adaptation because the
  original layout details are underspecified; do not label it paper-faithful.
- FocusChip uses shared ROI proposals, not learned FocusPixels or the original
  AutoFocus multi-scale network.
- Alternative inference and the full fallback/reset policy are not yet wired
  into the temporal runner. Stage 02 must integrate through the existing
  pipeline and compare on the shared, predeclared protocol without tuning on
  the evaluation data.
- The source validation split has prior model-selection/diagnostic reuse as
  documented in the audit; this implementation makes no claim that it is an
  untouched external test set.
