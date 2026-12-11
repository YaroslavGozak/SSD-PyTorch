# Stage 02 — historical and Stage 4-aligned open-loop results

## Status and scope

The original results below were produced before the user-directed Stage 4
tracker alignment. They use SORT defaults and are retained as historical
evidence; they must not be reported as results from the current Stage 4-aligned
Stage 02 protocol. The SSD Stage 4-aligned track uses `StaticPaddingTracker` and has completed
smoke, full evaluation, and its fixed 800-frame pair-evaluation target run.
The parallel YOLO26n track now uses its frozen Stage 3 configuration and its
own CA-derived target set; its full and target evaluations are also complete.
Stage 03 artifacts were prepared separately; this Stage 02 addendum does not
rerun or modify them.

The original run is under `outputs/roi_ablation/02_controlled/evaluation/`;
the retimed SORT rerun is under
`outputs/roi_ablation/02_controlled_retimed/evaluation/`. Both are immutable
historical outputs.

The run used the current 5,064-frame audit manifest
(`6daa585af9a75d9fc390be20157e850d62c24e03f970bfc32b16e70e3cdd8041`):
320 calibration frames and 4,744 held-out final-candidate frames, from 508
videos, with no overlap. The calibration and candidate rows partition the
source exactly. The manifest hash differs from the older documented hash; row
checks passed and the current manifest was used without substitution.

The historical Stage 4 cost profile was incompatible with the frozen Stage 3
configuration and selection hashes. It was rejected and recalibrated with the
existing profiler on the disjoint 320-frame calibration split only. All nine
methods used the same frozen ROI-SSD-MobileNet checkpoint, 320x320 model input,
preprocessing, full-frame cache, sequential SORT ROI cache, SORT defaults,
postprocessing, and common keyframe/empty-ROI fallback. GT was used only for
evaluation. This remains an open-loop comparison; it does not support
closed-loop error-accumulation claims.

The 30-frame/3-video smoke completed for every method. On the full run, each of
the nine method logs contains 5,064 frames. The runner verified, for every
frame, identical `roi_input_hash`, source ROI-cache hash, frame ID, and order
across methods.

## Historical SORT run — held-out final-candidate results

The table reports mAP as percentages, FPS as `N / sum(frame latency)`, actual
tensor pixels divided by full-frame input pixels, and GT coverage by one
segment (strict / at least 90%). The listed FPS values are from the retimed
SORT run; the earlier process-suspended CA timing is discussed below and is
not used in the table.

| Method | mAP50 | mAP50:95 | FPS | Tensor area ratio | GT coverage (%) |
|---|---:|---:|---:|---:|---:|
| FULL | 83.488 | 49.309 | 42.450 | 1.000 | 100.00 / 100.00 |
| NONE | 70.218 | 40.773 | 9.614 | 0.929 | 91.44 / 96.04 |
| OVERLAP | 77.276 | 43.535 | 40.231 | 0.542 | 94.99 / 97.77 |
| FCG | 81.855 | 44.195 | 42.661 | 0.812 | 99.33 / 99.54 |
| CA | 79.677 | 43.950 | 4.204 | 0.593 | 95.58 / 98.07 |
| FULL-TECH | 79.677 | 43.950 | 4.202 | 0.593 | 95.58 / 98.07 |
| PAD-150 | 83.413 | 49.065 | 42.881 | 0.953 | 99.72 / 99.82 |
| PAD-192 | 81.991 | 47.704 | 43.996 | 0.884 | 99.53 / 99.94 |
| PAD-256 | 80.767 | 45.246 | 44.479 | 0.858 | 99.50 / 99.82 |

The shared non-forced-ROI slice contains 4,093 frames and is also reported
separately. For example, mAP50 is 83.575 for FULL, 68.674 for NONE, 79.189 for
CA, 81.245 for FCG, and 83.487 for PAD-150. It does not replace the primary
all-frame or held-out result. Absolute and relative comparisons against both
FULL and NONE, along with calibration and all-frame slices, are in
`comparison_vs_full_and_none.csv` and `summary.csv`.

## Findings and limitations

- PAD-150 is closest to FULL quality in this run, but it failed to fit the
  shared ROIs in 3,551 of 4,744 held-out frames and reused cached full-frame
  detections on those frames. PAD-192 and PAD-256 had 2,976 and 1,970 such
  failures. Their quality and latency therefore reflect substantial fallback,
  not successful packing on every frame. This is a limitation of the
  controlled native-scale packing adaptation, not evidence that the paper
  method itself fails at these rates.
- On the held-out slice, FCG retains 81.855 mAP50 at 0.812 tensor-area ratio;
  OVERLAP retains 77.276 at 0.542. These quality/area trade-offs are visible in
  the reports and should not be reduced to FPS alone.
- CA and FULL-TECH made 11,219,831 cost-candidate evaluations on the
  held-out slice. FULL-TECH selected cached full-frame fallback on 106
  held-out frames (111 over all frames). The CA merger is computationally
  sensitive to frames with many candidates; several ordinary frames took over
  10 seconds in ROI formation.
- The first run's CA log for frame `00127006:27` included 198,036 seconds in
  `roi_formation_s`, consistent with process suspension during timing. That
  run is preserved unchanged, but its CA FPS is invalid. The full evaluation
  was rerun to a fresh output directory with the same checksummed caches and
  cost profile. On the rerun, CA's held-out total is 1,128.4 seconds (4.204
  FPS), compared with 111.8 seconds (42.450 FPS) for FULL. CA per-frame latency
  has 22.4 ms median, 871.8 ms p95, and a 22.30-second maximum; 19 frames took
  over 10 seconds. Thus the corrected result still shows substantial
  cost-merger overhead, including genuine high-cost frames.
- Detection-geometry comparison reports 43,572 FULL detections over all
  frames. PAD-150 had a 1.36-pixel mean center shift; PAD-192, 6.08 pixels;
  PAD-256, 12.53 pixels. These remain controlled adaptations: the
  implementation uses common SORT proposals, native-scale tiles, and
  predeclared canvases; it is not a paper-faithful PaD reproduction.
- The FCG generator likewise remains a fixed geometric adaptation, not the
  learned multi-scale AutoFocus system. No conclusions about either paper's
  full method should be inferred from these results.

## Latest Stage 4-aligned run (`02_ca_speedup`) — held-out final-candidate results

The table reports mAP as percentages, FPS as `N / sum(frame latency)`, actual
tensor pixels divided by full-frame input pixels, and GT coverage by one
segment (strict / at least 90%). These are the 4,744 held-out final-candidate
frames from the latest full rerun; the 320-frame calibration split and
all-frame results are also in its `summary.csv`.

| Method | mAP50 | mAP50:95 | FPS | Tensor area ratio | GT coverage (%) |
|---|---:|---:|---:|---:|---:|
| FULL | 83.488 | 49.309 | 44.429 | 1.000 | 100.00 / 100.00 |
| NONE | 81.224 | 44.755 | 32.523 | 1.112 | 98.98 / 99.16 |
| OVERLAP | 82.531 | 46.833 | 44.256 | 0.946 | 98.98 / 99.16 |
| FCG | 82.869 | 48.102 | 43.272 | 0.977 | 99.64 / 99.74 |
| CA | 82.531 | 46.833 | 44.900 | 0.946 | 98.98 / 99.16 |
| FULL-TECH | 82.531 | 46.833 | 45.068 | 0.946 | 98.98 / 99.16 |
| PAD-150 | 83.488 | 49.309 | 44.357 | 1.000 | 100.00 / 100.00 |
| PAD-192 | 83.488 | 49.309 | 44.370 | 1.000 | 100.00 / 100.00 |
| PAD-256 | 83.446 | 49.182 | 44.344 | 0.997 | 99.95 / 100.00 |

The shared non-forced-ROI slice contains 3,582 frames and is reported
separately; it does not replace the primary all-frame or held-out result.
Per-method absolute and relative comparisons against FULL and NONE are in
`comparison_vs_full_and_none.csv`.

## Additional Stage 02 audit — FULL-TECH and CA-DIVERGENCE

This addendum reuses the frozen 5,064-frame caches, model configurations,
cost profiles, and per-frame Stage 02 logs. It does not change ROI parameters
or overwrite any earlier Stage 02 results. Only CA and OVERLAP were rerun for
five alternating-order timing passes on the YOLO26n divergence set.

### FULL-TECH fallback and area validation

The audit recomputed the affine full-frame cost for every non-forced
FULL-TECH frame and checked the recorded decision against
`segment_cost_ms >= full_frame_cost_ms`. For each fallback it also checked
the cached full-frame detections, frame geometry, tensor shape and pixel
count, logical detector-call / executed-forward counts, cached inference and
postprocess times, and that total latency includes the recorded components.
Forced empty-ROI and periodic-keyframe fallbacks are counted separately from
adaptive cost-selected full-frame fallbacks.

| Model / scope | Adaptive FULL | Forced fallback (empty / keyframe) | Segmented route | Fallback outputs validated | Cost decisions checked | CA vs FULL-TECH detection / area mismatches |
|---|---:|---:|---:|---:|---:|---:|
| SSD, all 5,064 frames | 1,538 | 1,482 (1,078 / 404) | 2,044 | 3,020 / 3,020 | 3,582 / 3,582 | 0 / 0 |
| SSD, 800 pair-eval targets | 469 | 0 (0 / 0) | 331 | 469 / 469 | 800 / 800 | 0 / 0 |
| SSD, 800-target rerun | 469 | 0 (0 / 0) | 331 | 469 / 469 | 800 / 800 | 0 / 0 |
| YOLO26n, all 5,064 frames | 765 | 1,078 (631 / 447) | 3,221 | 1,843 / 1,843 | 3,986 / 3,986 | 0 / 0 |
| YOLO26n, 1,474 pair-eval targets | 324 | 0 (0 / 0) | 1,150 | 324 / 324 | 1,474 / 1,474 | 0 / 0 |

No fallback-accounting bug was found. In particular, SSD FULL-TECH used the
cached full-frame detections, full input tensor area, and cached inference /
postprocess times on all 469 adaptive FULL choices in the 800-target run.
CA and FULL-TECH had identical detections and per-frame tensor pixel counts
across all 800 targets, so identical mAP50 (84.470), mAP50:95 (45.175), and
Tensor Area Ratio (0.957) are expected, not evidence that the fallback branch
was skipped. The remaining 331 frames used the same CA segment route.

Segment formation and decision time is recorded as `roi_formation_s`; the
runner's end-to-end frame latency is the greater of the component sum and
method wall time, so fallback decision overhead is not discarded. The audit
found no inconsistent cost choices. Existing outputs required no correction
or rerun.

### CA-DIVERGENCE manifests and geometry

The subset compares canonical, order-independent segment sets from the frozen
full-stream CA and OVERLAP logs. It records both emitted
`method_segments_xyxy` and the snapped inference crops in
`segments_used_xyxy`.

| Model | Full source | CA pair-eval set | Divergent frames | Share of source / pair-eval set | Held-out / calibration divergences |
|---|---:|---:|---:|---:|---:|
| SSD | 5,064 | 800 | 0 | 0% / 0% | 0 / 0 |
| YOLO26n | 5,064 | 1,474 | 56 | 1.106% / 3.798% | 50 / 6 |

The 50 YOLO26n held-out divergences are 1.054% of the 4,744 held-out source
frames and 3.626% of the 1,379 held-out CA pair-evaluation frames. The full
YOLO pair-evaluation set contains 95 calibration and 1,379 held-out frames.
All 56 divergences are pair-evaluation frames, none are forced fallbacks, and
they span 13 videos. The SSD divergence manifest is deliberately empty; no
quality or timing statistics are estimated for an empty subset.

All 56 YOLO cases differ by segment count: CA emits one segment and OVERLAP
emits two. At the emitted-method-geometry level, the CA segment equals the
union hull of two pairwise-disjoint OVERLAP segments in all 56 cases. This is
consistent with profitable cost-aware merging across separated ROIs to avoid
the per-crop call overhead. Crop-grid snapping changes the exact inference
rectangles: 43 CA used-crop boxes contain both OVERLAP crops, 17 are exact
hulls, and the two snapped OVERLAP crops have positive-area intersection in
20 cases even though their emitted method rectangles are disjoint.

The candidate counters recorded 4,697 pair evaluations for SSD's 800 targets
and 16,887 for YOLO26n's 1,474 targets; every logged candidate comparison had
positive predicted gain. These are candidate evaluations across the greedy
process, not counts of unique ROI pairs. No case of CA rejecting an
economically non-positive candidate was observed in these runs, so that
behavior cannot be compared empirically here.

Immutable manifests:

- `subsets/ca_divergence_roi_ssd_mobilenet.json`
- `subsets/ca_divergence_yolo26n.json`

### YOLO26n method comparison — held-out divergence frames

The following results use only the 50 held-out divergent frames. FPS and
latency are conditional on this geometry-selected subset; they are not
full-stream throughput. Metrics use the existing Stage 02 detector outputs
and frozen evaluation protocol.

| Method | mAP50 | mAP50:95 | Conditional FPS | Median / P95 latency (ms) | Tensor area ratio |
|---|---:|---:|---:|---:|---:|
| FULL | 85.050 | 54.892 | 35.46 | 25.35 / 46.44 | 1.000 |
| NONE | 80.096 | 50.778 | 25.17 | 33.51 / 75.75 | 0.733 |
| OVERLAP | 82.056 | 57.453 | 31.72 | 28.78 / 40.72 | 0.637 |
| FCG | 84.167 | 54.686 | 38.86 | 23.55 / 38.81 | 0.902 |
| CA | 85.393 | 56.902 | 44.06 | 21.34 / 29.22 | 0.782 |
| FULL-TECH | 85.393 | 56.902 | 46.71 | 20.50 / 28.77 | 0.782 |

| Method | Detector calls / network forwards | Formation time (ms, total) | Predicted selected / segment / full cost (ms, total) | Measured inference / total latency (ms, total) |
|---|---:|---:|---:|---:|
| FULL | 50 / 0 | 0.000 | 1,117.303 / 1,117.303 / 1,117.303 | 1,392.947 / 1,409.898 |
| NONE | 122 / 122 | 0.037 | 1,542.399 / 1,542.399 / 1,117.303 | 1,948.272 / 1,986.154 |
| OVERLAP | 100 / 100 | 1.436 | 1,289.491 / 1,289.491 / 1,117.303 | 1,544.220 / 1,576.393 |
| FCG | 50 / 50 | 6.579 | 1,049.339 / 1,049.339 / 1,117.303 | 1,257.308 / 1,286.780 |
| CA | 50 / 50 | 11.566 | 965.840 / 965.840 / 1,117.303 | 1,101.307 / 1,134.797 |
| FULL-TECH | 50 / 46 | 13.756 | 965.840 / 965.840 / 1,117.303 | 1,034.463 / 1,070.384 |

FULL uses the frozen full-frame detections and timing cache for all 50 frames,
so its 50 logical calls correspond to zero network forwards in this comparison.
FULL-TECH likewise reuses cached full-frame outputs on its four fallback
frames; its 46 network forwards are only for segmented routes. Inference and
latency columns are the recorded Stage 02 timings; only CA and OVERLAP were
freshly timed in the repeated-measurement section below.

On this selected held-out slice, CA is 3.337 percentage points higher than
OVERLAP on mAP50, but 0.551 points lower on mAP50:95. CA uses half as many
network forwards as OVERLAP and has a lower aggregate predicted segment cost,
at the cost of a larger tensor-area ratio. The 50-frame sample is descriptive
and video-clustered, not an independently sampled basis for significance or a
general full-stream speed claim.

### Repeated CA / OVERLAP timing

Five CPU timing passes were run on the 50 held-out divergence frames, with
CA/OVERLAP execution order alternated between passes. Every repeated CA and
OVERLAP frame matched the frozen per-frame detections and segment geometry.

| Method | Mean conditional FPS (range across 5 runs) | Mean median latency (ms) | Mean P95 latency (ms) | Mean ROI-formation time (ms/frame) |
|---|---:|---:|---:|---:|
| CA | 46.85 (45.58–48.88) | 21.00 | 27.20 | 0.212 |
| OVERLAP | 32.37 (31.48–32.99) | 29.70 | 42.35 | 0.026 |

The repeated conditional timing is about 1.45x higher for CA on this subset.
This result is limited to the divergent held-out frames and does not estimate
full-stream FPS. All per-repeat and per-frame timing records, including the
calibration rows, are retained separately.

### Visual examples and interpretation

The images show emitted segment geometry, ground truth, and detector boxes.
Per-frame TP/FP/FN are confidence-ordered class-aware IoU50 diagnostics used
only to choose illustrations, not per-frame AP estimates.

- [Held-out example where CA has better IoU50 matching](../../outputs/roi_ablation/02_ca_divergence/yolo26n/visualizations/ca_vs_overlap_00048005_18.jpg): CA has TP=3, FP=5, FN=0; OVERLAP has TP=2, FP=10, FN=1.
- [Held-out example with a CA false-positive trade-off](../../outputs/roi_ablation/02_ca_divergence/yolo26n/visualizations/ca_vs_overlap_00107000_179.jpg): both have TP=2 and FN=0; CA has FP=6 versus OVERLAP's FP=3.

Full per-frame comparisons, method summaries, repeated timings, fallback
audit tables, and configs are in
`outputs/roi_ablation/02_ca_divergence/`. No prior Stage 02 result or cache
was modified. The new focused divergence/fallback tests and both frozen
FULL-TECH audits pass. This addendum is complete; no Stage 03 work was
performed as part of it.

## CA speedup rerun — comparison with prior Stage 4-aligned run

Both Stage 4-aligned runs used the same 4,744-frame final-candidate split,
frozen model, runtime signature, StaticPaddingTracker ROI cache, and full-frame
detections. The follow-up `02_ca_speedup` used a revised `AffineCostMerger`
implementation and a freshly calibrated cost profile. Its ROI cache SHA-256
matches the previous aligned run; its cost-profile coefficients were
recalibrated (`K_ms`: 10.1202 to 10.2038; `c_ms_per_pixel`: 0.000153629 to
0.000166633).

| Run | CA mAP50 | CA mAP50:95 | CA FPS | CA time (s) | Mean input ROIs/frame | ROI formation (s) | Cost candidate evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical SORT | 79.677 | 43.950 | 4.204 | 1,128.4 | 8.642 | 1,031.268 | 11,219,831 |
| Initial Stage 4 aligned | 82.531 | 46.833 | 43.954 | 107.931 | 1.086 | 0.642 | 4,344 |
| `02_ca_speedup` | 82.531 | 46.833 | 44.900 | 105.658 | 1.086 | 0.185 | 4,344 |

Compared with the previous aligned run, CA ROI-formation time fell by 71.2%
(3.48x), while candidate evaluations and outputs stayed the same. The CA
per-frame segment choices, detections, fallbacks, and ROI input hashes matched
exactly across all 5,064 frames; mAP did not change.

End-to-end CA throughput rose 2.15% (43.954 to 44.900 FPS), but FULL throughput
also rose 3.99% (42.725 to 44.429 FPS). CA's throughput relative to FULL
therefore narrowed from 1.0288x to 1.0106x. This indicates a real reduction in
the recorded merger-formation component, but the small end-to-end gain does
not demonstrate a CA-specific overall speedup beyond run-wide timing changes.
The historical SORT-to-Stage-4 comparison is a separate tracker-policy change:
it reduces mean input ROIs from 8.642 to 1.086 and should not be attributed to
the CA implementation.

## Fixed CA pair-evaluation target subset — 800 frames

The immutable target manifest
`experiments/roi_ablation/subsets/ca_pair_eval_800.json` is derived from the
`02_ca_speedup` full-stream tracker cache and CA frame log. It selects only
frames with `cost_candidate_evaluations > 0`: 4,177 of 5,064 frames had at most
one ROI, 887 had two or more, and 87 of the latter were periodic keyframes
where pair merging was skipped. The 800 selected frames span 128 videos. This
is a conditional diagnostic slice selected using the frozen baseline CA run,
not an independent sample, and was not used for parameter tuning.

The runner reused full-stream caches and wrote method outputs to
`outputs/roi_ablation/02_ca_speedup/evaluation_subset_ca_pair_eval_800/`.
All nine methods have exactly 800 target rows with matching frame order and
shared ROI-input hashes. The table reports mAP as percentages, aggregate FPS
as `800 / sum(target-frame latency)`, and mean method segments per target
frame. Target-only FPS excludes the processing cost of non-target sequence
context; it is not an end-to-end stream throughput measurement.

| Method | mAP50 | mAP50:95 | FPS | Tensor area ratio | Median latency (ms) | P95 latency (ms) | Mean method segments/frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| FULL | 82.539 | 47.038 | 44.349 | 1.000 | 21.792 | 27.187 | 1.000 |
| NONE | 80.905 | 38.903 | 12.433 | 2.017 | 66.997 | 167.365 | 2.746 |
| OVERLAP | 84.470 | 45.175 | 36.045 | 0.957 | 25.376 | 40.361 | 1.000 |
| FCG | 82.788 | 46.529 | 34.285 | 0.983 | 24.931 | 39.722 | 1.000 |
| CA | 84.470 | 45.175 | 36.601 | 0.957 | 24.444 | 38.397 | 1.000 |
| FULL-TECH | 84.470 | 45.175 | 41.088 | 0.957 | 22.463 | 33.088 | 0.414 |
| PAD-150 | 82.539 | 47.038 | 44.214 | 1.000 | 21.865 | 27.242 | 0.000 |
| PAD-192 | 82.539 | 47.038 | 44.235 | 1.000 | 21.856 | 27.233 | 0.000 |
| PAD-256 | 82.539 | 47.038 | 44.238 | 0.997 | 21.853 | 27.236 | 0.000 |

On this target slice, CA has 1.931 percentage points higher mAP50 than FULL,
but 1.863 points lower mAP50:95 and 17.5% lower target-only FPS. It is
2.94x faster than NONE and improves both reported mAP metrics on this slice.
FULL-TECH falls back to cached full-frame detections on 469/800 targets, which
explains its throughput being closer to FULL. All PAD canvases fail to fit the
ROIs on all 800 targets and use cached full-frame detections; these numbers are
fallback results, not successful PaD packing performance. The target slice
must be interpreted alongside the primary full-manifest table, not as evidence
that CA improves overall speed.

The Stage 4-aligned full cache records `StaticPaddingTracker`, operational
confidence `0.5`, padding `128` at model input size `320x320`, and no hold-last;
full-frame detections remain thresholded at `0.01`. It covers all 5,064 frames.
The runner verified shared ROI identities across methods. The speedup rerun
preserves the prior tracker cache and full-frame detections.

## YOLO26n Stage 4-aligned run — all 5,064 frames

The YOLO26n track preserves the SSD track and uses its own frozen Stage 3
selection: operational confidence `0.1`, padding `64` at `320x320`, no
hold-last, full-frame detection threshold `0.01`, and stride-32-aligned ROI
crops. Its cost profile was freshly calibrated on the disjoint 320-frame
pilot split and is stored under
`outputs/roi_ablation/02_yolo26n/cost_calibration/`. It does not reuse the SSD
cost profile. The run is open-loop and uses the same 5,064-frame source
manifest, 320-frame calibration / 4,744-frame final-candidate partition, and
full-stream cache protocol.

The table below reports the full 5,064-frame stream, including the calibration
frames, as the full-set coverage result. The separate final-candidate slice is
the held-out basis for comparisons; all rows for that slice are in
`outputs/roi_ablation/02_yolo26n/evaluation/summary.csv`. mAP and GT coverage
are percentages; FPS is `N / sum(frame latency)`, tensor area is relative to
full-frame input, and GT coverage is strict / at-least-90%.

| Method | mAP50 | mAP50:95 | FPS | Tensor area ratio | GT coverage (%) |
|---|---:|---:|---:|---:|---:|
| FULL | 83.018 | 57.528 | 38.722 | 1.000 | 100.00 / 100.00 |
| NONE | 79.516 | 54.669 | 33.081 | 0.934 | 98.13 / 98.36 |
| OVERLAP | 81.906 | 56.939 | 47.355 | 0.778 | 98.36 / 98.53 |
| FCG | 82.515 | 57.364 | 44.372 | 0.879 | 99.30 / 99.43 |
| CA | 82.004 | 56.990 | 47.780 | 0.780 | 98.51 / 98.68 |
| FULL-TECH | 82.004 | 56.990 | 47.303 | 0.780 | 98.51 / 98.68 |
| PAD-160 | 82.919 | 57.505 | 38.893 | 0.992 | 99.79 / 99.79 |
| PAD-192 | 82.910 | 57.484 | 39.505 | 0.968 | 99.61 / 99.61 |
| PAD-256 | 82.914 | 57.509 | 41.270 | 0.915 | 99.49 / 99.55 |

### Held-out final-candidate comparison: SSD vs YOLO26n

Both model tracks use the same 4,744 final-candidate source frames. FPS is
`N / sum(frame latency)` for that slice. The detector, tracker ROI cache, and
cost profile are model-specific, so this compares the complete frozen model
configurations rather than isolating architecture alone. PAD canvases are
model-aligned variants: SSD PAD-150 versus YOLO PAD-160 (YOLO's nearest larger
stride-32 canvas); these are not identical canvas-size treatments.

| Method (SSD / YOLO) | SSD mAP50 | SSD mAP50:95 | SSD FPS | YOLO mAP50 | YOLO mAP50:95 | YOLO FPS |
|---|---:|---:|---:|---:|---:|---:|
| FULL | 83.488 | 49.309 | 44.429 | 83.110 | 57.835 | 38.694 |
| NONE | 81.224 | 44.755 | 32.523 | 79.563 | 54.903 | 32.996 |
| OVERLAP | 82.531 | 46.833 | 44.256 | 82.024 | 57.240 | 47.363 |
| FCG | 82.869 | 48.102 | 43.272 | 82.537 | 57.644 | 44.379 |
| CA | 82.531 | 46.833 | 44.900 | 82.108 | 57.285 | 47.642 |
| FULL-TECH | 82.531 | 46.833 | 45.068 | 82.108 | 57.285 | 47.206 |
| PAD-150 / PAD-160 | 83.488 | 49.309 | 44.357 | 83.052 | 57.818 | 38.813 |
| PAD-192 | 83.488 | 49.309 | 44.370 | 83.023 | 57.787 | 39.409 |
| PAD-256 | 83.446 | 49.182 | 44.344 | 82.998 | 57.834 | 41.202 |

On the held-out candidate slice, YOLO CA is 6.1% faster than SSD CA
(47.642 vs 44.900 FPS), with 0.423 percentage points lower mAP50 and 10.452
points higher mAP50:95. These are raw model-track results, not a paired
per-frame significance test. YOLO CA is also 23.1% faster than YOLO FULL on
this slice (47.642 vs 38.694 FPS), with a 1.002-point mAP50 and 0.550-point
mAP50:95 decrease.

## YOLO26n CA pair-evaluation target subset — 1,474 frames

The separate manifest
`experiments/roi_ablation/subsets/yolo26n_ca_pair_eval.json` was derived only
from YOLO's own 5,064-frame CA log. It selects frames with
`cost_candidate_evaluations > 0`: 1,474 frames across 234 videos. In the YOLO
full run, 3,430 frames had at most one candidate ROI, 1,634 had two or more,
and 160 of the latter were periodic keyframes without pair evaluations. The
target count therefore differs from SSD's 800; the manifests remain separate
conditional diagnostic slices, not independently sampled or interchangeable
paired sets.

The subset evaluation reused full-stream caches and processed sequence context
before scoring target rows. Its all-target summary below contains 95 calibration
frames and 1,379 final-candidate frames; the `final_candidate` slice in the
same output provides the held-out target-only metrics. Target-only FPS excludes
context-frame processing time and is not end-to-end stream throughput.

| Method | mAP50 | mAP50:95 | FPS | Tensor area ratio | Median latency (ms) | P95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| FULL | 80.276 | 51.621 | 39.039 | 1.000 | 24.066 | 33.273 |
| NONE | 73.601 | 46.350 | 18.457 | 1.307 | 44.911 | 111.134 |
| OVERLAP | 79.249 | 51.664 | 43.424 | 0.772 | 22.452 | 31.501 |
| FCG | 79.821 | 51.500 | 40.819 | 0.885 | 23.929 | 30.643 |
| CA | 79.460 | 51.842 | 44.603 | 0.778 | 22.325 | 28.663 |
| FULL-TECH | 79.460 | 51.842 | 44.704 | 0.778 | 21.709 | 29.497 |
| PAD-160 | 80.276 | 51.621 | 38.931 | 1.000 | 24.128 | 33.335 |
| PAD-192 | 80.344 | 51.651 | 39.108 | 0.992 | 24.019 | 33.267 |
| PAD-256 | 80.137 | 51.861 | 40.326 | 0.942 | 23.415 | 32.205 |

On the 1,379 held-out target frames, CA has 81.492 mAP50, 52.774 mAP50:95,
and 44.552 target-only FPS; FULL has 81.701, 52.370, and 39.060 FPS. This is a
conditional slice selected using the frozen CA run and should be interpreted
alongside the full-stream results, not as evidence of an unconditional
speedup.

Packing remains the key limitation. On all 1,474 targets, PAD-160 failed to fit
the ROI on all frames; PAD-192 failed on 1,456 and executed packed tiles on 18;
PAD-256 failed on 1,238 and executed packed tiles on 236. Their detection
quality and throughput are therefore dominated by cached full-frame fallback,
not successful packing. On the full 5,064-frame run, PAD-160 / PAD-192 /
PAD-256 had 3,931 / 3,732 / 2,794 ROI-fit failures, respectively. YOLO's
smaller frozen tracker padding did not eliminate the large merged-ROI fit
problem in this native-scale PaD adaptation.

## YOLO26n artifacts and validation

The YOLO full cache contains 5,064 frames across 508 videos and records
`StaticPaddingTracker`, confidence `0.1`, padding `64`, no hold-last, and
stride-32 ROI geometry. The full and subset evaluation directories each
contain nine method logs; all methods have identical frame order and
`roi_input_hash` values within each run (5,064 and 1,474 rows, respectively).
The target manifest's model, frame IDs, source/cache provenance, and CA
pair-evaluation selection were validated.

- Focused Stage 02 and subset unit tests: **17 passed**.
- YOLO full and target-subset evaluations completed for all nine methods.
- Python compilation and `git diff --check` passed; Git reported only existing
  CRLF/LF normalization warnings.
- The Stage 02 smoke validated all methods and stride-32 model inputs; it is
  diagnostic only and is not included as quality evidence.

**Stage 02 readiness:** both SSD and YOLO26n have completed the full 5,064-frame
run and their own CA-derived target run (SSD 800; YOLO26n 1,474). The full
stream remains the primary result; conditional target slices are reported
separately. Stage 03 is outside this Stage 02 update.

## Artifacts and validation

The historical SORT aggregates are in
`outputs/roi_ablation/02_controlled_retimed/evaluation/`; the initial
Stage 4-aligned aggregates are in
`outputs/roi_ablation/02_stage4_aligned/evaluation/`; and the latest full
rerun and fixed target subset are in
`outputs/roi_ablation/02_ca_speedup/evaluation/` and
`outputs/roi_ablation/02_ca_speedup/evaluation_subset_ca_pair_eval_800/`:

- `summary.csv` / `summary.json`: all, calibration, final-candidate, and
  non-forced-ROI metrics
- `comparison_vs_full_and_none.csv`: absolute and relative deltas against
  both baselines
- `detection_geometry_vs_full.csv` / `geometry_summary.json`: detection and
  region geometry comparisons
- `*_frames.jsonl`: per-frame predictions, shared ROI identity, geometry,
  fallbacks, timing components, and compact cost-merge counts

Historical SORT validation:

- Focused Stage 01/02 suite: **29 tests passed**.
- Python compilation and `git diff --check`: passed; Git reported only the
  existing CRLF/LF normalization warnings.
- The retimed run has 5,064 rows per method and reuses the same full-detection
  and SORT-cache hashes as the first run. Per-frame ROI identities and
  detections are identical between runs.

SSD Stage 4-aligned validation:

- Focused Stage 01/02 suite: **31 tests passed**; Python compilation and
  `git diff --check` passed.
- The 30-frame, 3-video smoke completed for all nine methods.
- The latest `02_ca_speedup` run contains 5,064 rows per method. Tracker
  provenance and common ROI identities were verified; the tracker cache and
  full-frame detections match the prior aligned run.
- CA's per-frame segmentation, detections, and fallback outputs match the
  prior aligned run exactly; only timing fields differ.
- Pair-evaluation subset selection tests and Stage 02 runner tests: **14
  passed**. The manifest contains the expected 800 frames from 128 videos and
  records source, cache, and CA-log checksums.
- The target-subset run completed for all nine methods with 800 rows each.
  Frame order and ROI input hashes match across methods; target subset
  provenance matches the frozen full-cache metadata and CA log.

The SSD Stage 4-aligned results and historical SORT results remain as
documented above; use the aligned results, not the historical SORT table, for
the current SSD protocol. The YOLO26n track is reported separately above.
This additional audit made no Stage 03 changes.
