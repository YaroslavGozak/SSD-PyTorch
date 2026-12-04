# ROI ablation method components

This package adds method utilities to the existing detector, dataset, tracker,
and evaluator path. It does not create an alternate training pipeline or modify
existing experiment outputs.

## Reused dissertation components

| Existing component | Location | Reuse |
|---|---|---|
| Common ImageNet-VID validation manifest and class schema | `final_experiments/01_audit/val_manifest.jsonl`; `final_experiments/01_audit/audit_report.md` | Keep its 5,064-frame order, video IDs, labels, and evaluator semantics. |
| Selected ROI detector | `final_experiments/FINAL_EXPERIMENTS_MANIFEST.md`; frozen config snapshots under `final_experiments/pilot_windows/configs/` | Use existing checkpoints and preprocessing; no retraining. |
| Previous-frame ROI proposals | `tools/trackers/static_padding_tracker.py` | Supply its proposals to the new packer/chip generator. The generator API also accepts SORT or any other existing ROI producer. |
| Crop handling, coordinate transforms, NMS, inference | `tools/helpers/pipeline.py` | Keep as the integration boundary for later controlled runs. |
| Cost-aware merger and measurements | `experiments/cpu_pilot/run_pilot.py`; `experiments/final_end_to_end_benchmark.py` | Retain CA/FULL-TECH as existing baselines; these utilities do not replace them. |
| Quality evaluator | `tools/infer.py` (`compute_map`) | Reuse for subsequent controlled measurements. |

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

Use the existing key-frame/reset/fallback policy when integrating this
controlled mode into the temporal runner. The original paper's interval and
detector settings differ from the frozen dissertation setup.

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

## Existing baseline evidence

`final_experiments/pilot_windows/pipeline_smoke_summary.csv` contains the
existing 20-frame FF/SEG/CA/FULL-TECH smoke for YOLO26n and
ROI-SSD-MobileNetV3. It is diagnostic evidence only and does not validate PaD
or FocusChip. `visualize.py` uses saved detections from that smoke for an
illustration; it does not treat the smoke subset as a new evaluation set.

## Checks

Run focused geometry tests:

```powershell
.\.venv\Scripts\python.exe -m unittest experiments.roi_ablation.tests.test_roi_methods
```

Generate synthetic and real-frame method overlays without overwriting prior
visuals:

```powershell
.\.venv\Scripts\python.exe -m experiments.roi_ablation.visualize
```
