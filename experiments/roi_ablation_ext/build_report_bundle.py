"""Collect the ROI-merger ablation results into one self-contained folder for writing up.

Copies the small JSON/CSV artifacts (manifests, cost profiles, sweeps, selections, evaluation tables) and
flattens every per-run ``summary.json`` into long-format CSVs. Per-frame jsonl files and detection caches
are not copied (too large); their location is listed in the report. Read-only on ``outputs/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "outputs" / "roi_ablation_ext"

CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
SCALARS = ("mAP50", "mAP50_95", "recall50", "num_frames", "scored_gt", "ignore_regions",
           "detections_ignored_at_50", "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "FPS_total",
           "detector_calls", "executed_network_forwards", "mean_candidate_rois", "mean_method_segments",
           "tensor_pixels_over_full_frame_input", "gt_full_coverage", "gt_90_percent_coverage",
           "mean_detection_count", "total_time_s", "roi_formation_s", "packing_s", "preprocessing_s",
           "inference_s", "postprocess_s")


def flatten_summary(path: Path, base: Dict[str, Any]) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for method, slices in data["methods"].items():
        for slice_name, m in slices.items():
            row = dict(base, method=method, slice=slice_name)
            for key in SCALARS:
                row[key] = m.get(key)
            n = max(1, int(m.get("num_frames") or 1))
            for key in ("roi_formation_s", "packing_s", "preprocessing_s", "inference_s", "postprocess_s"):
                row[key.replace("_s", "_ms_per_frame")] = (m[key] / n * 1000.0) if m.get(key) is not None else None
            fb = m.get("fallback_reasons") or {}
            row["fallback_frames"] = sum(fb.values())
            row["fallback_reasons"] = json.dumps(fb, sort_keys=True)
            for cls in CLASSES:
                pc = (m.get("per_class") or {}).get(cls)
                row[f"gt_{cls}"] = pc["gt"] if pc else None
                row[f"AP50_{cls}"] = pc["AP50"] if pc else None
            rows.append(row)
    rows_meta = {"ca_implementation": data.get("ca_implementation", "reference_audit_mode(legacy)")}
    for r in rows:
        r.update(rows_meta)
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def copy(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    else:
        print("missing:", src)


def collect_runs(dataset: str, scope: str, base_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # opcheck_* runs are superseded (NCHW-input timing bias) and deliberately excluded.
    # ``iso`` (one process per method, MOT17 only): ``iso_c0.10_p{P}_stride2_{method}`` with optional ``_r2`` / ``_r3`` clean re-measurement.
    kinds = "cmp|eval|fast|iso" if dataset == "mot17" else "cmp|eval|fast"
    pat = re.compile(r"^(?:(?P<kind>" + kinds + r")_c(?P<conf>[\d.]+)_p(?P<pad>\d+)|(?P<full>full_only))_stride(?P<stride>\d+)"
                     r"(?:_(?P<iso>overlap|fcg|ca|full_tech)(?:_r(?P<rev>\d+))?)?(?:_rerun_(?P<rerun>.+))?$")
    for prof_dir in sorted(base_dir.glob("L*")):
        runs = prof_dir / scope / "runs"
        if not runs.is_dir():
            continue
        for run in sorted(runs.iterdir()):
            m = pat.match(run.name)
            if not m or not (run / "summary.json").is_file():
                continue
            base = {"dataset": dataset, "scope": scope, "profile": prof_dir.name, "run_kind": m["kind"] or "full_only",
                    "conf": float(m["conf"]) if m["conf"] else None, "padding": int(m["pad"]) if m["pad"] else None, "frame_stride": int(m["stride"]),
                    "rerun_of_method": m["rerun"] or "", "iso_rev": int(m["rev"] or 0) if m["iso"] else "", "run_dir": run.relative_to(OUT_ROOT).as_posix()}
            rows.extend(flatten_summary(run / "summary.json", base))
    # A clean re-measurement (``*_rerun_<x>``) supersedes the same method's rows of the base run.
    rerun_dirs: Dict[tuple, str] = {}
    for r in rows:
        if r["rerun_of_method"]:
            rerun_dirs[(r["run_kind"], r["profile"], r["padding"], r["method"])] = r["run_dir"]
    # Isolated runs: the highest revision (_r3 > _r2 > original) of a (profile, padding, method) cell is the one used.
    best_iso: Dict[tuple, tuple] = {}
    for r in rows:
        if r["iso_rev"] != "":
            key = (r["profile"], r["padding"], r["method"])
            if key not in best_iso or r["iso_rev"] > best_iso[key][0]:
                best_iso[key] = (r["iso_rev"], r["run_dir"])
    for r in rows:
        key = (r["run_kind"], r["profile"], r["padding"], r["method"])
        if r["iso_rev"] != "":
            top = best_iso[(r["profile"], r["padding"], r["method"])]
            r["superseded_by_rerun"] = top[1] if r["iso_rev"] < top[0] else ""
        else:
            r["superseded_by_rerun"] = rerun_dirs.get(key, "") if not r["rerun_of_method"] else ""
    return rows


def analysis_table(md_path: Path, heading_prefix: str) -> str:
    """Return the first markdown table that follows the '## <heading_prefix>' heading of ANALYSIS.md."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## " + heading_prefix))
    table = []
    for ln in lines[start + 1:]:
        if ln.startswith("|"):
            table.append(ln)
        elif table:
            break
    return "\n".join(table)


def render_report(out: Path) -> None:
    import subprocess
    import sys
    from datetime import date

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import report_tables as t

    d = out / "data"
    mot_meta = json.loads((d / "mot17" / "manifest_meta.json").read_text(encoding="utf-8"))
    vis_meta = json.loads((d / "visdrone" / "manifest_meta.json").read_text(encoding="utf-8"))
    vis_long = t.read_csv(d / "visdrone" / "calibration_runs_long.csv")
    mot17_long = t.read_csv(d / "mot17" / "evaluation_runs_long.csv")
    # Isolated MOT17 runs hold one method each; FULL (cache-derived, identical in every run) comes from the fast runs.
    mot17_iso_long = [r for r in mot17_long if r["run_kind"] == "iso" and not r.get("superseded_by_rerun")] + [
        dict(r, run_kind="iso") for r in mot17_long
        if r["run_kind"] == "fast" and r["method"] == "FULL" and not r.get("superseded_by_rerun")]
    mot17_iso = t.read_csv(d / "mot17" / "evaluation_table_iso.csv")
    tables = {
        "seq_mot17": t.sequence_table(mot_meta, False),
        "seq_visdrone": t.sequence_table(vis_meta, True),
        "cost": t.cost_table(sorted((d / "mot17" / "cost").glob("cost_profile_*.json")), "MOT17") + "\n\n"
                + t.cost_table(sorted((d / "visdrone" / "cost").glob("cost_profile_*.json")), "VisDrone"),
        "sweep_visdrone": t.sweep_table({p: d / "visdrone" / "calibration_sweeps" / p / "sweep_grid.csv"
                                         for p in ("L640", "L960", "L1344")}),
        "mot17_matrix": t.mot17_eval_matrix(mot17_iso, fast=True),
        "mot17_matrix_shared": t.mot17_eval_matrix(t.read_csv(d / "mot17" / "evaluation_table_fast.csv"), fast=True),
        "mot17_iso_vs_shared": t.mot17_iso_vs_shared(mot17_iso),
        "mot17_matrix_ref": t.mot17_eval_matrix(t.read_csv(d / "mot17" / "evaluation_table.csv"), fast=False),
        "mot17_breakdown": t.breakdown_table(mot17_iso_long, "iso"),
        "fast_vs_estimate": t.measured_vs_estimate_table(t.read_csv(d / "mot17" / "evaluation_table_fast.csv"),
                                                         t.read_csv(d / "mot17" / "evaluation_table.csv"),
                                                         t.read_csv(d / "mot17" / "fast_merger_estimate.csv"), mot17_long),
        "fast_estimate": t.fast_estimate_table(t.read_csv(d / "mot17" / "fast_merger_estimate.csv")),
        "vd_full": t.visdrone_full_perclass(vis_long, "yolo26n") + "\n\n"
                   + t.visdrone_full_perclass(t.read_csv(d / "visdrone" / "yolo26m_full_probe_long.csv"), "yolo26m"),
        "vd_cmp": t.visdrone_cmp_table(vis_long),
        "mot17_perseq": t.per_sequence_table(mot17_iso_long, "iso"),
        "vd_iso_matrix": t.visdrone_iso_matrix(t.read_csv(d / "visdrone" / "isolated_comparison_table.csv")),
        "vd_iso_vs_shared": t.visdrone_iso_vs_shared(t.read_csv(d / "visdrone" / "isolated_comparison_table.csv")),
        "vd_iso_retention": t.visdrone_iso_retention(t.read_csv(d / "visdrone" / "isolated_comparison_table.csv")),
        "order_effect": t.order_effect_table(t.read_csv(d / "order_effect_diagnostics.csv")),
        "sb_e2e": t.shape_bucketing_e2e(t.read_csv(d / "shape_bucketing" / "e2e_visdrone_L1344_p17.csv")),
        "sb_replay": t.shape_bucketing_replay(json.loads((d / "shape_bucketing" / "compare_vd1344_r1.json").read_text(encoding="utf-8")),
                                              json.loads((d / "shape_bucketing" / "compare_vd1344_bigcache_r1.json").read_text(encoding="utf-8"))),
        "ret_a": analysis_table(d / "mot17" / "analysis" / "ANALYSIS.md", "Retention A"),
        "ret_b": analysis_table(d / "mot17" / "analysis" / "ANALYSIS.md", "Retention B"),
        "tau_table": analysis_table(d / "mot17" / "analysis" / "ANALYSIS.md", "τ / A_full"),
        "spearman": analysis_table(d / "mot17" / "analysis" / "ANALYSIS.md", "Spearman"),
        "mot17_cmp": t.visdrone_cmp_table(t.read_csv(d / "mot17" / "calibration_runs_long.csv")),
    }
    text = (Path(__file__).resolve().parent / "report_template.md").read_text(encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    text = text.replace("{{GENERATED}}", date.today().isoformat()).replace("{{COMMIT}}", commit)
    for key, value in tables.items():
        text = text.replace("{{T:%s}}" % key, value)
    if "{{" in text:
        raise SystemExit("unreplaced placeholder in template")
    (out / "REPORT.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_ROOT / "report_bundle")
    args = parser.parse_args()
    out: Path = args.out
    data = out / "data"
    mot, vis = OUT_ROOT / "mot17", OUT_ROOT / "visdrone"

    # --- timing-protocol diagnostics and VisDrone fast / isolated comparisons
    copy(OUT_ROOT / "order_effect_diagnostics.csv", data / "order_effect_diagnostics.csv")
    for f in (OUT_ROOT / "shape_bucketing").glob("*"):
        if f.is_file() and f.suffix in (".csv", ".json"):
            copy(f, data / "shape_bucketing" / f.name)
    copy(vis / "isolated_comparison" / "isolated_comparison_table.csv", data / "visdrone" / "isolated_comparison_table.csv")
    copy(vis / "isolated_comparison" / "substitutions.txt", data / "visdrone" / "isolated_comparison_substitutions.txt")
    copy(vis / "fast_comparison" / "fast_comparison_table.csv", data / "visdrone" / "shared_loop_comparison_table.csv")
    copy(vis / "fast_comparison" / "substitutions.txt", data / "visdrone" / "shared_loop_comparison_substitutions.txt")
    for log in ("fast_cmp.log", "fast_cmp_rerun_tails.log", "iso_cmp.log", "order_test.log"):
        copy(vis / "logs" / log, data / "visdrone" / "logs" / log)
    copy(mot / "10_isolated_check.log", data / "mot17" / "logs" / "10_isolated_check.log")
    # --- MOT17 artifacts
    for src, dst in (("analysis_iso", "analysis"), ("analysis", "analysis_shared_loop")):
        for f in (mot / src).iterdir():
            if f.is_file() and f.name != "per_frame_dependencies.csv.gz":
                copy(f, data / "mot17" / dst / f.name)
    for name in ("manifest/manifest_meta.json",):
        copy(mot / name, data / "mot17" / Path(name).name)
    for prof in ("L320", "L640", "L1920"):
        copy(mot / prof / "selection.json", data / "mot17" / f"selection_{prof}.json")
        for f in (mot / prof / "calibration").glob("sweep_*"):
            if f.is_file():
                copy(f, data / "mot17" / "calibration_sweeps" / prof / f.name)
        copy(mot / "03_calibration" / "cost" / f"cost_profile_{prof}.json", data / "mot17" / "cost" / f"cost_profile_{prof}.json")
        copy(mot / "03_calibration" / "cost" / f"cost_raw_{prof}.csv", data / "mot17" / "cost" / f"cost_raw_{prof}.csv")
    for prof in ("L320", "L640"):
        for f in ("decision.json", "summary.json", "meta.json"):
            copy(mot / "02_preprocessing_check" / prof / f, data / "mot17" / "preprocessing_check" / prof / f)
    copy(mot / "evaluation_summary" / "evaluation_table.csv", data / "mot17" / "evaluation_table.csv")
    copy(mot / "evaluation_summary" / "evaluation_table_fast.csv", data / "mot17" / "evaluation_table_fast.csv")
    copy(mot / "evaluation_summary" / "evaluation_table_iso.csv", data / "mot17" / "evaluation_table_iso.csv")
    copy(mot / "evaluation_summary" / "fast_merger_estimate.csv", data / "mot17" / "fast_merger_estimate.csv")
    for name in ("substitutions.txt", "substitutions_fast.txt", "substitutions_iso.txt"):
        copy(mot / "evaluation_summary" / name, data / "mot17" / name)
    for name in ("06_evaluation.log", "07_rerun_none_p48.log", "08_fast_evaluation.log", "09_rerun_tails.log",
                 "11_isolated_evaluation.log", "12_rerun_iso_tails.log", "12_rerun_iso_tails_r3.log"):
        copy(mot / name, data / "mot17" / "logs" / name)
    write_csv(data / "mot17" / "evaluation_runs_long.csv", collect_runs("mot17", "evaluation", mot))
    write_csv(data / "mot17" / "calibration_runs_long.csv", collect_runs("mot17", "calibration", mot))

    # --- VisDrone artifacts
    for name in ("manifest/manifest_meta.json", "00_audit/audit.json", "00_audit/camera_motion.json"):
        copy(vis / name, data / "visdrone" / Path(name).name)
    for prof in ("L640", "L960", "L1344"):
        for f in (vis / prof / "calibration").glob("sweep_*"):
            if f.is_file():
                copy(f, data / "visdrone" / "calibration_sweeps" / prof / f.name)
        copy(vis / "03_calibration" / "cost" / f"cost_profile_{prof}.json", data / "visdrone" / "cost" / f"cost_profile_{prof}.json")
        copy(vis / "03_calibration" / "cost" / f"cost_raw_{prof}.csv", data / "visdrone" / "cost" / f"cost_raw_{prof}.csv")
    write_csv(data / "visdrone" / "calibration_runs_long.csv", collect_runs("visdrone", "calibration", vis))
    probe = OUT_ROOT / "visdrone_probe_yolo26m"
    copy(probe / "class_policy_probe.json", data / "visdrone" / "yolo26m_class_policy_probe.json")
    write_csv(data / "visdrone" / "yolo26m_full_probe_long.csv", collect_runs("visdrone_yolo26m_probe", "calibration", probe))

    # --- code excerpts (reference for the methods section)
    ext = ROOT / "experiments" / "roi_ablation_ext"
    for f in ("profiles.py", "fast_merger.py", "fast_shape.py", "evaluation.py", "detector.py", "dataset_spec.py",
              "caches.py", "open_loop.py", "shape_bucketing.py", "run_shape_bucketing_e2e.py",
              "summarize_shape_bucketing.py", "PHASE0_AUDIT.md"):
        copy(ext / f, out / "code_reference" / f)
    copy(ROOT / "experiments" / "roi_ablation" / "roi_methods.py", out / "code_reference" / "roi_methods_frozen.py")
    copy(ROOT / "experiments" / "cpu_pilot" / "run_pilot.py", out / "code_reference" / "run_pilot_frozen.py")
    copy(ROOT / "experiments" / "roi_ablation" / "stage02_runner.py", out / "code_reference" / "stage02_runner_frozen.py")
    copy(ROOT / "tools" / "trackers" / "static_padding_tracker.py", out / "code_reference" / "static_padding_tracker.py")
    render_report(out)
    print("bundle written to", out)


if __name__ == "__main__":
    main()
