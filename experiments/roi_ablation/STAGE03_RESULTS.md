# Stage 03 — Stateful end-to-end results

## Status and scope

Full Stage 03 runs are complete for YOLO26n and ROI-SSD-MobileNet. Each model
has one shared FULL baseline and 16 stateful configurations: eight organization
methods under STATIC and SORT ROI formation. Each of the 17 per-configuration
logs contains all 5,064 source frames. Their frame IDs and order were checked
against the source manifest and are identical across configurations.

The source split has 320 calibration and 4,744 final-candidate frames. The
model-specific CA pair-evaluation targets contain 1,474 YOLO frames and 800
SSD frames; the corresponding final-candidate target slices have 1,379 and 742
frames. These targets were selected from each model's Stage 02 CA run, so they
are conditional diagnostic slices, not independent samples and not suitable
for tuning.

The runner forms every configuration's ROIs from its own preceding outputs.
It reuses the Stage 02 full-detection cache for FULL and fallback results,
including the cached full-frame inference timings; the Stage 02 shared ROI
cache is not used to form proposals. The shared FULL baseline updates a
disposable STATIC tracker for consistent accounting, but never consumes its
ROIs. Target-slice metrics are computed after the full stream has been
processed, so non-target frames still provide state context. Target-only FPS
includes only target-frame latencies in its denominator; it is conditional
latency, not end-to-end throughput for a stream that also processes context
frames.

Results are descriptive, with no confidence intervals or significance tests.
FPS is calculated as frames divided by the sum of per-frame latency, including
tracker update. Runtime provenance records an Intel i9-9900KF, PyTorch CPU,
and Windows 11; these rates are not GPU or Raspberry Pi measurements. Metrics
are not to be compared across detector models.

## Full 5,064-frame results

mAP values are percentages. Area ratio is total model-input pixels divided by
full-frame input pixels. Full-frame path share is the fraction of frames whose
selected output is FULL or a fallback; in this experiment those outputs and
their inference times are replayed from the immutable cache.

### YOLO26n

| Formation | Method | mAP50 (%) | mAP50:95 (%) | FPS | Area ratio | Full-frame path (%) |
|---|---|---:|---:|---:|---:|---:|
| COMMON | FULL | 83.018 | 57.528 | 38.71 | 1.000 | 100.00 |
| STATIC | NONE | 79.117 | 53.694 | 28.04 | 1.072 | 21.68 |
| STATIC | OVERLAP | 81.866 | 56.849 | 48.29 | 0.776 | 21.80 |
| STATIC | FCG | 82.541 | 57.328 | 48.02 | 0.879 | 21.50 |
| STATIC | CA | 81.935 | 56.907 | 49.62 | 0.777 | 21.80 |
| STATIC | FULL-TECH | 81.935 | 56.907 | 48.64 | 0.777 | 36.57 |
| STATIC | PAD-160 | 82.961 | 57.499 | 38.93 | 0.991 | 98.83 |
| STATIC | PAD-192 | 82.826 | 57.478 | 39.64 | 0.968 | 95.02 |
| STATIC | PAD-256 | 82.940 | 57.463 | 41.95 | 0.915 | 76.36 |
| SORT | NONE | 79.373 | 53.851 | 28.16 | 1.106 | 21.17 |
| SORT | OVERLAP | 81.940 | 56.898 | 48.25 | 0.781 | 21.15 |
| SORT | FCG | 82.601 | 57.397 | 46.13 | 0.880 | 21.03 |
| SORT | CA | 82.021 | 56.974 | 47.26 | 0.783 | 21.15 |
| SORT | FULL-TECH | 82.021 | 56.974 | 46.61 | 0.783 | 36.69 |
| SORT | PAD-160 | 82.932 | 57.491 | 38.13 | 0.991 | 98.78 |
| SORT | PAD-192 | 82.895 | 57.484 | 38.69 | 0.968 | 95.00 |
| SORT | PAD-256 | 82.827 | 57.406 | 40.65 | 0.918 | 77.29 |

### ROI-SSD-MobileNet

| Formation | Method | mAP50 (%) | mAP50:95 (%) | FPS | Area ratio | Full-frame path (%) |
|---|---|---:|---:|---:|---:|---:|
| COMMON | FULL | 83.488 | 48.847 | 44.47 | 1.000 | 100.00 |
| STATIC | NONE | 81.354 | 44.753 | 30.02 | 1.158 | 30.53 |
| STATIC | OVERLAP | 82.411 | 46.622 | 40.19 | 0.947 | 30.47 |
| STATIC | FCG | 82.838 | 47.650 | 41.84 | 0.977 | 29.58 |
| STATIC | CA | 82.411 | 46.622 | 40.56 | 0.947 | 30.47 |
| STATIC | FULL-TECH | 82.411 | 46.622 | 41.28 | 0.947 | 61.26 |
| STATIC | PAD-150 | 83.488 | 48.847 | 44.40 | 1.000 | 100.00 |
| STATIC | PAD-192 | 83.488 | 48.847 | 44.40 | 1.000 | 100.00 |
| STATIC | PAD-256 | 83.469 | 48.730 | 44.40 | 0.997 | 99.15 |
| SORT | NONE | 81.667 | 44.420 | 28.52 | 1.189 | 27.78 |
| SORT | OVERLAP | 82.670 | 46.489 | 40.52 | 0.945 | 27.80 |
| SORT | FCG | 82.842 | 47.651 | 41.70 | 0.976 | 27.29 |
| SORT | CA | 82.670 | 46.489 | 40.29 | 0.945 | 27.80 |
| SORT | FULL-TECH | 82.670 | 46.489 | 40.78 | 0.945 | 59.32 |
| SORT | PAD-150 | 83.488 | 48.847 | 43.55 | 1.000 | 100.00 |
| SORT | PAD-192 | 83.495 | 48.851 | 43.54 | 1.000 | 99.96 |
| SORT | PAD-256 | 83.465 | 48.740 | 43.57 | 0.996 | 98.83 |

## Held-out final-candidate comparisons

The final-candidate slice (4,744 frames) excludes the 320-frame calibration
split. The table highlights FULL, FCG, CA, and FULL-TECH; all method/slice
values remain available in each model's `summary.csv`.

| Model | Formation | Method | mAP50 (%) | mAP50:95 (%) | FPS | Full-frame path (%) |
|---|---|---|---:|---:|---:|---:|
| YOLO26n | COMMON | FULL | 83.110 | 57.835 | 38.68 | 100.00 |
| YOLO26n | STATIC | FCG | 82.560 | 57.602 | 47.98 | 21.59 |
| YOLO26n | STATIC | CA | 82.000 | 57.175 | 49.58 | 21.80 |
| YOLO26n | STATIC | FULL-TECH | 82.000 | 57.175 | 48.52 | 36.57 |
| YOLO26n | SORT | FCG | 82.616 | 57.665 | 46.07 | 21.14 |
| YOLO26n | SORT | CA | 82.121 | 57.244 | 47.08 | 21.25 |
| YOLO26n | SORT | FULL-TECH | 82.121 | 57.244 | 46.41 | 36.93 |
| ROI-SSD-MobileNet | COMMON | FULL | 83.488 | 49.309 | 44.41 | 100.00 |
| ROI-SSD-MobileNet | STATIC | FCG | 83.026 | 48.165 | 41.84 | 29.78 |
| ROI-SSD-MobileNet | STATIC | CA | 82.462 | 47.031 | 40.60 | 30.65 |
| ROI-SSD-MobileNet | STATIC | FULL-TECH | 82.462 | 47.031 | 41.30 | 61.64 |
| ROI-SSD-MobileNet | SORT | FCG | 82.963 | 48.143 | 41.70 | 27.53 |
| ROI-SSD-MobileNet | SORT | CA | 82.717 | 46.871 | 40.28 | 27.97 |
| ROI-SSD-MobileNet | SORT | FULL-TECH | 82.717 | 46.871 | 40.76 | 59.53 |

## CA pair-evaluation target results

The following is the final-candidate part of each CA-derived target set:
1,379 YOLO frames and 742 SSD frames. These are selected conditionally from
Stage 02 CA pair evaluations and should be interpreted beside, not instead of,
the full-stream and held-out results.

| Model | Formation | Method | Frames | mAP50 (%) | mAP50:95 (%) | Target-only FPS | Full-frame path (%) |
|---|---|---|---:|---:|---:|---:|---:|
| YOLO26n | COMMON | FULL | 1,379 | 81.701 | 52.370 | 39.04 | 100.00 |
| YOLO26n | STATIC | NONE | 1,379 | 75.065 | 45.005 | 14.43 | 0.15 |
| YOLO26n | STATIC | OVERLAP | 1,379 | 80.616 | 51.841 | 49.27 | 0.36 |
| YOLO26n | STATIC | FCG | 1,379 | 81.107 | 51.983 | 49.42 | 0.07 |
| YOLO26n | STATIC | CA | 1,379 | 80.773 | 52.038 | 51.90 | 0.36 |
| YOLO26n | STATIC | FULL-TECH | 1,379 | 80.773 | 52.038 | 50.07 | 20.38 |
| YOLO26n | STATIC | PAD-160 | 1,379 | 81.658 | 52.339 | 39.13 | 99.35 |
| YOLO26n | STATIC | PAD-192 | 1,379 | 81.579 | 52.486 | 39.43 | 97.46 |
| YOLO26n | STATIC | PAD-256 | 1,379 | 81.729 | 52.591 | 41.77 | 81.36 |
| YOLO26n | SORT | NONE | 1,379 | 74.957 | 45.412 | 14.64 | 0.22 |
| YOLO26n | SORT | OVERLAP | 1,379 | 81.020 | 52.047 | 49.32 | 0.22 |
| YOLO26n | SORT | FCG | 1,379 | 81.206 | 52.121 | 46.98 | 0.15 |
| YOLO26n | SORT | CA | 1,379 | 81.227 | 52.306 | 47.33 | 0.22 |
| YOLO26n | SORT | FULL-TECH | 1,379 | 81.227 | 52.306 | 46.46 | 21.90 |
| YOLO26n | SORT | PAD-160 | 1,379 | 81.608 | 52.310 | 37.97 | 99.13 |
| YOLO26n | SORT | PAD-192 | 1,379 | 81.586 | 52.464 | 38.17 | 97.17 |
| YOLO26n | SORT | PAD-256 | 1,379 | 81.747 | 52.825 | 40.01 | 82.60 |
| ROI-SSD-MobileNet | COMMON | FULL | 742 | 83.444 | 48.318 | 44.36 | 100.00 |
| ROI-SSD-MobileNet | STATIC | NONE | 742 | 80.065 | 40.065 | 12.63 | 1.21 |
| ROI-SSD-MobileNet | STATIC | OVERLAP | 742 | 83.918 | 46.230 | 38.70 | 0.67 |
| ROI-SSD-MobileNet | STATIC | FCG | 742 | 83.878 | 48.101 | 40.68 | 0.40 |
| ROI-SSD-MobileNet | STATIC | CA | 742 | 83.918 | 46.230 | 39.34 | 0.67 |
| ROI-SSD-MobileNet | STATIC | FULL-TECH | 742 | 83.918 | 46.230 | 40.46 | 59.84 |
| ROI-SSD-MobileNet | STATIC | PAD-150 | 742 | 83.444 | 48.318 | 44.24 | 100.00 |
| ROI-SSD-MobileNet | STATIC | PAD-192 | 742 | 83.444 | 48.318 | 44.24 | 100.00 |
| ROI-SSD-MobileNet | STATIC | PAD-256 | 742 | 83.444 | 48.318 | 44.24 | 100.00 |
| ROI-SSD-MobileNet | SORT | NONE | 742 | 83.481 | 41.497 | 11.80 | 0.40 |
| ROI-SSD-MobileNet | SORT | OVERLAP | 742 | 85.636 | 46.613 | 39.00 | 0.67 |
| ROI-SSD-MobileNet | SORT | FCG | 742 | 86.345 | 47.905 | 40.01 | 0.00 |
| ROI-SSD-MobileNet | SORT | CA | 742 | 85.636 | 46.613 | 38.92 | 0.67 |
| ROI-SSD-MobileNet | SORT | FULL-TECH | 742 | 85.636 | 46.613 | 39.91 | 59.43 |
| ROI-SSD-MobileNet | SORT | PAD-150 | 742 | 83.444 | 48.318 | 42.85 | 100.00 |
| ROI-SSD-MobileNet | SORT | PAD-192 | 742 | 83.444 | 48.318 | 42.83 | 100.00 |
| ROI-SSD-MobileNet | SORT | PAD-256 | 742 | 83.444 | 48.318 | 42.84 | 100.00 |

## Findings

### Cost-aware merging

- **YOLO26n:** CA is faster than FULL on the complete stream under both
  formations: 49.62 vs 38.71 FPS for STATIC (+28.2%), and 47.26 vs 38.71 FPS
  for SORT (+22.1%). This trades away about 1.08/1.00 mAP50 percentage points
  and 0.62/0.55 mAP50:95 points, respectively. On the held-out candidate
  frames the conclusion is similar: CA is +28.2% / +21.7% faster than FULL,
  with approximately 1.11 / 0.99 mAP50 points lower.
- **ROI-SSD-MobileNet:** CA does not speed up the complete stream versus FULL:
  40.56 vs 44.47 FPS (STATIC, −8.8%) and 40.29 vs 44.47 FPS (SORT, −9.4%).
  It also loses about 1.08/0.82 mAP50 points and 2.22/2.36 mAP50:95 points.
  The held-out slice has the same direction. Thus Stage 03 supports a CA
  speed/quality tradeoff for YOLO, but not a speedup claim for SSD.
- The target-final slice shows higher CA mAP50 for SSD than FULL (+0.47 points
  STATIC; +2.19 SORT), but lower mAP50:95 and 11–12% lower target-only FPS.
  These target results are conditioned on Stage 02 CA pair evaluations; they
  are not evidence of an overall-stream improvement.

### FCG, NONE, and formation

- FCG is the strongest quality/latency compromise on the YOLO full stream:
  it stays within 0.48 mAP50 and 0.20 mAP50:95 points of FULL for STATIC while
  reaching 48.02 FPS (+24.1%); SORT is within 0.42/0.13 points at 46.13 FPS
  (+19.2%). CA is faster than FCG for YOLO, but FCG retains more quality.
- For SSD, FCG improves on CA in both mAP metrics and is slightly faster, but
  remains slower than FULL (41.84 FPS STATIC and 41.70 SORT versus 44.47).
- NONE is consistently a poor tradeoff: it is slower than merged methods,
  with mean tensor area above full-frame area on both models and lower mAP.
  Independent ROI crops create substantial repeated input work.
- STATIC-to-SORT differences in full-stream mAP are generally small. SORT is
  not an isolated association-only treatment: its wrapper also has
  class-agnostic association, hold-last behavior, and different track lifecycle
  rules. Interpret the contrast as the documented tracker-policy package.

### FULL-TECH and PaD limitations

- FULL-TECH selected `cost_prefers_full_frame` on 748/787 YOLO frames and
  1,559/1,596 SSD frames for STATIC/SORT, in addition to the common no-ROI and
  periodic-keyframe fallbacks. Relative to CA, this increased full-frame path
  share by about 15 percentage points for YOLO and 31 points for SSD.
- FULL-TECH produced exactly the same per-frame detections as CA for each
  model and formation. Consequently it has identical mAP, while changing
  latency only modestly: slower than CA for YOLO, slightly faster for SSD,
  and still below FULL throughput on SSD.
- PAD results must not be interpreted as successful packing throughput.
  Packing frequently failed with `roi_does_not_fit_canvas`. For example,
  YOLO STATIC PAD-160 had that failure on 3,919 frames and used the full-frame
  path on 5,005/5,064 frames. SSD STATIC PAD-150 and PAD-192 used the
  full-frame path on all 5,064 frames. Their near-FULL accuracy and speed are
  therefore fallback-dominated, not evidence that these controlled PaD
  adaptations efficiently processed the ROIs.

## Limitations and next use

- Do not aggregate the two detectors' scores or FPS; their frozen models and
  evaluation behavior differ.
- The target set is conditional on Stage 02 CA, and target-only FPS excludes
  time for non-target context frames. Full-stream and held-out candidate
  results remain the primary evidence.
- The STATIC/SORT comparison changes more than the association algorithm.
- PaD is a controlled adaptation, not a paper-faithful reproduction. Full
  AutoFocus, a further backbone, and GT trajectory-identity metrics were not
  run. The audited labels have no GT track IDs.
- These are single-run descriptive measurements. No parameter tuning was
  performed on target frames, but uncertainty intervals and repeated-run
  variance are not reported.

Machine-readable summaries, configuration provenance, and per-frame outputs
are in:

- `outputs/roi_ablation/03_end_to_end/yolo26n/full/`
- `outputs/roi_ablation/03_end_to_end/roi_ssd_mobilenet/full/`

Use each run's `summary.csv` for every method and slice, `run_config.json` for
frozen inputs and provenance, and `frames/` for per-frame verification.
