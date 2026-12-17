"""MOT17 post-hoc analyses on the fast-merger evaluation runs (read-only; no detector is run).

1. Accuracy-retention tables: best speed-up whose relative mAP50 is >= 95 / 98 / 99 % of FULL.
   * protocol A (calibration-selected): padding chosen on the *calibration* comparison runs
     (smallest operating padding whose calibration rel mAP50 >= threshold; calibration comparison runs, sequences 09+10, stride 4 for L320/L640 and 8 for L1920), then reported on the
     evaluation split. Only methods with calibration accuracy runs (FCG, FULL-TECH).
   * protocol B (post hoc, evaluation split): best padding among the four operating points by the
     evaluation result itself. Descriptive upper bound, not a selectable protocol.
2. Dependencies of the speed-up on: candidate ROI count, ROI-union area fraction, total segment area
   (tensor pixels / full-frame pixels), number of network runs, formation-time share, tau / A_full.
   Frame-level binned speed-ups (ratio of summed FULL latency to summed method latency over the frames
   of a bin; non-forced frames only) and run-level tables (profile x padding x method x sequence).

Writes ``outputs/roi_ablation_ext/mot17/analysis/`` (CSV, PNG, ANALYSIS.md). Existing files are not
overwritten unless --overwrite.

    python experiments/roi_ablation_ext/analyze_mot17_dependencies.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_report_bundle as bundle  # noqa: E402

MOT = ROOT / "outputs" / "roi_ablation_ext" / "mot17"
AN = MOT / "analysis"
SOURCE = "shared"  # "shared" = fast_* shared-loop runs (order-biased); "iso" = one process per method (primary)
PROFILES = (320, 640, 1920)
METHODS = ("OVERLAP", "FCG", "CA", "FULL-TECH")
FILES = {"FULL": "full", "OVERLAP": "overlap", "FCG": "fcg", "CA": "ca", "FULL-TECH": "full_tech"}
THRESHOLDS = (0.95, 0.98, 0.99)
MASK_SCALE = 4
# fixed categorical slots 1-4 of the default palette (blue, orange, aqua, yellow), one per method
COLORS = {"OVERLAP": "#257de0", "FCG": "#f47230", "CA": "#00b894", "FULL-TECH": "#f2a600"}
MARKERS = {"OVERLAP": "o", "FCG": "s", "CA": "^", "FULL-TECH": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def read_jsonl(path: Path, keys):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows.append({k: r.get(k) for k in keys})
    return rows


def union_fraction(boxes, width, height) -> float:
    if not boxes:
        return 0.0
    s = MASK_SCALE
    mask = np.zeros((int(np.ceil(height / s)), int(np.ceil(width / s))), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        x0, x1 = max(0, x0), min(width, x1)
        y0, y1 = max(0, y0), min(height, y1)
        if x1 > x0 and y1 > y0:
            mask[int(y0 // s):int(np.ceil(y1 / s)), int(x0 // s):int(np.ceil(x1 / s))] = True
    return float(mask.mean())


def method_file(L: int, pad: int, method: str) -> Path:
    runs = MOT / f"L{L}" / "evaluation" / "runs"
    name = f"{FILES[method]}_frames.jsonl"
    if SOURCE == "iso" and method != "FULL":
        base = runs / f"iso_c0.10_p{pad}_stride2_{FILES[method]}"
        for suffix in ("_r3", "_r2", ""):  # clean re-measurements are preferred over the original run
            cand = base.with_name(base.name + suffix) / name
            if cand.exists():
                return cand
        raise FileNotFoundError(base)
    rerun = runs / f"fast_c0.10_p{pad}_stride2_rerun_tails" / name
    return rerun if rerun.exists() else runs / f"fast_c0.10_p{pad}_stride2" / name


def build_frames() -> pd.DataFrame:
    meta = json.loads((MOT / "manifest" / "manifest_meta.json").read_text(encoding="utf-8"))["sequences"]
    keys = ("frame_id", "video_id", "common_forced_fallback_reason", "fallback_reason", "tensor_shapes_hw",
            "executed_network_forwards", "tensor_pixels_over_full_frame_input", "roi_formation_s", "inference_s",
            "total_latency_s", "candidate_roi_count", "method_segment_count")
    out = []
    for L in PROFILES:
        cost = json.loads((MOT / "03_calibration" / "cost" / f"cost_profile_L{L}.json").read_text(encoding="utf-8"))["fit"]
        K, c = cost["K_ms"], cost["c_ms_per_pixel"]
        selection = json.loads((MOT / f"L{L}" / "selection.json").read_text(encoding="utf-8"))
        for pad in selection["operating_points"]:
            roi_path = MOT / f"L{L}" / "evaluation" / "cache" / f"rois_c0.10_p{pad}" / "tracker_rois.jsonl"
            rois = {}
            with roi_path.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    boxes = r["candidate_rois_xyxy"]
                    rois[r["frame_id"]] = json.loads(boxes) if isinstance(boxes, str) else boxes
            full = {r["frame_id"]: r for r in read_jsonl(method_file(L, pad, "FULL"), keys)}
            union_cache = {}
            for method in METHODS:
                for r in read_jsonl(method_file(L, pad, method), keys):
                    f = full[r["frame_id"]]
                    seq = r["video_id"]
                    shapes = r["tensor_shapes_hw"]
                    a_full = f["tensor_shapes_hw"][0][0] * f["tensor_shapes_hw"][0][1]
                    if r["frame_id"] not in union_cache:
                        union_cache[r["frame_id"]] = union_fraction(rois[r["frame_id"]], meta[seq]["width"], meta[seq]["height"])
                    out.append({
                        "profile": L, "padding": pad, "method": method, "frame_id": r["frame_id"], "sequence": seq,
                        "forced": bool(r["common_forced_fallback_reason"]), "fallback": r["fallback_reason"] or "",
                        "candidates": r["candidate_roi_count"], "segments": r["method_segment_count"],
                        "union_frac": union_cache[r["frame_id"]], "forwards": r["executed_network_forwards"],
                        "seg_area_frac": r["tensor_pixels_over_full_frame_input"], "A_full": a_full,
                        "formation_ms": r["roi_formation_s"] * 1000, "inference_ms": r["inference_s"] * 1000,
                        "total_ms": r["total_latency_s"] * 1000, "full_ms": f["total_latency_s"] * 1000,
                        "pred_inference_ms": sum(K + c * h * w for h, w in shapes), "pred_full_ms": K + c * a_full,
                    })
    return pd.DataFrame(out)


def speed(df: pd.DataFrame) -> float:
    return df["full_ms"].sum() / df["total_ms"].sum()


def retention_tables(fast: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cal = pd.DataFrame(bundle.collect_runs("mot17", "calibration", MOT))
    cal = cal[(cal["slice"] == "all") & (cal["run_kind"] == "cmp") & (cal["conf"] == 0.1)]
    # one comparison stride per profile (calibration used stride 4 for L320/L640 and 8 for L1920)
    cal = cal[cal["frame_stride"] == cal.groupby("profile")["frame_stride"].transform("min")]
    cal_rel = {}
    for (prof, pad), g in cal.groupby(["profile", "padding"]):
        full = g[g["method"] == "FULL"]["mAP50"].iloc[0]
        for _, r in g.iterrows():
            cal_rel[(int(prof[1:]), int(pad), r["method"])] = r["mAP50"] / full
    ev = {(int(r.profile), int(r.padding), r.method): r for r in fast.itertuples()}
    rows_a, rows_b = [], []
    for L in PROFILES:
        pads = sorted({k[1] for k in ev if k[0] == L})
        for tau in THRESHOLDS:
            for m in METHODS:
                ok_eval = [p for p in pads if ev[(L, p, m)].rel_mAP50 >= tau]
                if ok_eval:
                    p = max(ok_eval, key=lambda q: ev[(L, q, m)].speed_vs_full)
                    r = ev[(L, p, m)]
                    rows_b.append({"profile": f"L{L}", "threshold": tau, "method": m, "padding": p, "rel_mAP50": r.rel_mAP50,
                                   "speed_mean": r.speed_vs_full, "speed_median": r.speed_vs_full_median})
                else:
                    rows_b.append({"profile": f"L{L}", "threshold": tau, "method": m, "padding": None, "rel_mAP50": None,
                                   "speed_mean": None, "speed_median": None})
                if m not in ("FCG", "FULL-TECH"):
                    continue
                ok_cal = [p for p in pads if cal_rel.get((L, p, m), 0) >= tau]
                if ok_cal:
                    p = min(ok_cal)
                    r = ev[(L, p, m)]
                    rows_a.append({"profile": f"L{L}", "threshold": tau, "method": m, "padding": p,
                                   "calibration_rel_mAP50": cal_rel[(L, p, m)], "evaluation_rel_mAP50": r.rel_mAP50,
                                   "holds_on_evaluation": bool(r.rel_mAP50 >= tau), "speed_mean": r.speed_vs_full,
                                   "speed_median": r.speed_vs_full_median})
                else:
                    rows_a.append({"profile": f"L{L}", "threshold": tau, "method": m, "padding": None,
                                   "calibration_rel_mAP50": None, "evaluation_rel_mAP50": None,
                                   "holds_on_evaluation": None, "speed_mean": None, "speed_median": None})
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def run_level(frames: pd.DataFrame, cost: dict) -> pd.DataFrame:
    rows = []
    groups = frames.groupby(["profile", "padding", "method"])
    for (L, pad, m), g in groups:
        slices = [("all", g)] + [(f"seq:{s}", gs) for s, gs in g.groupby("sequence")]
        for name, gs in slices:
            nf = gs[~gs["forced"]]
            a_full = gs["A_full"].mean()
            tau = cost[L]["tau"]
            rows.append({
                "profile": f"L{L}", "padding": pad, "method": m, "slice": name, "frames": len(gs), "non_forced_frames": len(nf),
                "speed": speed(gs), "speed_non_forced": speed(nf) if len(nf) else np.nan,
                "pred_inference_speed": gs["pred_full_ms"].sum() / gs["pred_inference_ms"].sum(),
                "mean_candidates": nf["candidates"].mean(), "mean_union_frac": nf["union_frac"].mean(),
                "mean_seg_area_frac": gs["seg_area_frac"].mean(), "mean_seg_area_frac_non_forced": nf["seg_area_frac"].mean(),
                "mean_forwards": gs["forwards"].mean(), "mean_forwards_non_forced": nf["forwards"].mean(),
                "formation_share": gs["formation_ms"].sum() / gs["total_ms"].sum(), "A_full": a_full, "tau_px": tau,
                "tau_over_A_full": tau / a_full, "fallback_frame_share_non_forced": float((nf["fallback"] != "").mean()) if len(nf) else np.nan,
            })
    return pd.DataFrame(rows)


BIN_SPECS = {
    "candidates": ([0, 5, 10, 15, 20, 30, 40, 60, 1000], "candidate ROIs per frame"),
    "union_frac": ([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.01], "ROI-union area / frame area"),
    "seg_area_frac": ([0, 0.2, 0.4, 0.6, 0.8, 0.99, 1.01], "executed tensor pixels / full-frame pixels"),
    "forwards": ([0, 1, 2, 3, 4, 6, 1000], "network runs per frame (categories; last = 7 or more)"),
    "formation_share": ([-0.001, 0.005, 0.02, 0.04, 0.06, 0.1, 0.2, 1.01], "formation time / frame latency"),
}


def binned(frames: pd.DataFrame) -> pd.DataFrame:
    nf = frames[~frames["forced"]].copy()
    nf["formation_share"] = nf["formation_ms"] / nf["total_ms"]
    rows = []
    for cov, (edges, _label) in BIN_SPECS.items():
        nf["_bin"] = pd.cut(nf[cov], edges, right=(cov in ("candidates", "forwards")), include_lowest=True)
        for (L, m, b), g in nf.groupby(["profile", "method", "_bin"], observed=True):
            if len(g) < 30:
                continue
            rows.append({"covariate": cov, "profile": f"L{L}", "method": m, "bin": str(b), "bin_mid": b.mid, "frames": len(g),
                         "speed": speed(g), "mean_formation_ms": g["formation_ms"].mean(), "mean_inference_ms": g["inference_ms"].mean(),
                         "mean_full_ms": g["full_ms"].mean()})
    return pd.DataFrame(rows)


def style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=9)


def plot_binned(b: pd.DataFrame, path_dir: Path) -> list[str]:
    names = []
    for cov, (_e, label) in BIN_SPECS.items():
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        for ax, L in zip(axes, PROFILES):
            style(ax)
            sub = b[(b["covariate"] == cov) & (b["profile"] == f"L{L}")]
            if cov == "forwards":
                cats = ["1", "2", "3", "4", "5-6", "7+"]  # bin (-0.001, 1] also holds any 0-forward frame
                order = {"(-0.001, 1.0]": 0, "(1.0, 2.0]": 1, "(2.0, 3.0]": 2, "(3.0, 4.0]": 3, "(4.0, 6.0]": 4, "(6.0, 1000.0]": 5}
                sub = sub.assign(bin_mid=sub["bin"].map(order))
                ax.set_xticks(range(len(cats)))
                ax.set_xticklabels(cats)
            for m in METHODS:
                s = sub[sub["method"] == m].sort_values("bin_mid")
                if len(s):
                    ax.plot(s["bin_mid"], s["speed"], color=COLORS[m], marker=MARKERS[m], ms=5, lw=1.6, label=m)
            ax.axhline(1.0, color="#999999", lw=1, ls="--")
            ax.set_title(f"L{L}", color=INK, fontsize=11, loc="left")
            ax.set_xlabel(label, color=INK2, fontsize=9)
        axes[0].set_ylabel("speed-up vs FULL (Σ latency ratio)", color=INK2, fontsize=9)
        axes[0].legend(frameon=False, fontsize=8, loc="best")
        fig.tight_layout()
        name = f"speedup_vs_{cov}.png"
        fig.savefig(path_dir / name, dpi=140, facecolor="white")
        plt.close(fig)
        names.append(name)
    return names


def plot_scatter(rl: pd.DataFrame, path_dir: Path) -> list[str]:
    names = []
    r = rl[rl["slice"] == "all"]
    # measured vs cost-model-predicted (inference-only)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    style(ax)
    for m in METHODS:
        s = r[r["method"] == m]
        ax.scatter(s["pred_inference_speed"], s["speed"], color=COLORS[m], marker=MARKERS[m], s=34, label=m, edgecolor="white", linewidth=0.8)
    lim = [0.5, max(r["pred_inference_speed"].max(), r["speed"].max()) * 1.05]
    ax.plot(lim, lim, color="#999999", lw=1, ls="--")
    ax.set_xlabel("cost-model prediction, inference only (K + c·H·W summed over runs)", color=INK2, fontsize=9)
    ax.set_ylabel("measured speed-up (end to end)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path_dir / "measured_vs_predicted_speedup.png", dpi=140, facecolor="white")
    plt.close(fig)
    names.append("measured_vs_predicted_speedup.png")
    # speed vs formation share
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    style(ax)
    for m in METHODS:
        s = r[r["method"] == m]
        ax.scatter(100 * s["formation_share"], s["speed"], color=COLORS[m], marker=MARKERS[m], s=34, label=m, edgecolor="white", linewidth=0.8)
    ax.axhline(1.0, color="#999999", lw=1, ls="--")
    ax.set_xlabel("formation time share of frame latency (%)", color=INK2, fontsize=9)
    ax.set_ylabel("measured speed-up (end to end)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path_dir / "speedup_vs_formation_share_runs.png", dpi=140, facecolor="white")
    plt.close(fig)
    names.append("speedup_vs_formation_share_runs.png")
    # speed vs tau/A_full with the single-forward model
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    style(ax)
    s_all = rl[(rl["slice"] != "all") & (rl["method"].isin(["FULL-TECH", "CA"]))]
    for m in ("CA", "FULL-TECH"):
        s = s_all[s_all["method"] == m]
        ax.scatter(s["tau_over_A_full"], s["speed"], color=COLORS[m], marker=MARKERS[m], s=22, alpha=0.8, label=f"{m} (profile × sequence × padding)",
                   edgecolor="white", linewidth=0.5)
    xs = np.logspace(np.log10(max(1e-3, s_all["tau_over_A_full"].min() * 0.7)), np.log10(s_all["tau_over_A_full"].max() * 1.3), 100)
    for a, ls in ((0.4, "-"), (0.7, "--")):
        ax.plot(xs, (xs + 1) / (xs + a), color="#444444", lw=1.1, ls=ls, label=f"ideal, one forward, segment area {a:.1f}·A_full")
    ax.set_xscale("log")
    ax.set_xlabel("τ / A_full   (τ = K / c;  A_full = full-frame input pixels)", color=INK2, fontsize=9)
    ax.set_ylabel("measured speed-up (end to end)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path_dir / "speedup_vs_tau_over_A_full.png", dpi=140, facecolor="white")
    plt.close(fig)
    names.append("speedup_vs_tau_over_A_full.png")
    return names


def spearman_table(rl: pd.DataFrame) -> pd.DataFrame:
    cols = {"mean_candidates": "candidate ROIs", "mean_union_frac": "ROI-union fraction", "mean_seg_area_frac": "segment area fraction",
            "mean_forwards": "network runs", "formation_share": "formation share", "tau_over_A_full": "τ/A_full"}
    rows = []
    sub = rl[rl["slice"] != "all"]
    for scope, g in [("L320", sub[sub["profile"] == "L320"]), ("L640", sub[sub["profile"] == "L640"]), ("L1920", sub[sub["profile"] == "L1920"]),
                     ("pooled", sub)]:
        for m in METHODS:
            gm = g[g["method"] == m]
            row = {"scope": scope, "method": m, "runs": len(gm)}
            for c, label in cols.items():
                row[label] = gm["speed"].corr(gm[c], method="spearman") if gm[c].nunique() > 2 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def fmt_md(df: pd.DataFrame, floats: int = 3) -> str:
    def f(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{floats}f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def tau_table(cost: dict, frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for L in PROFILES:
        sub = frames[frames["profile"] == L].drop_duplicates(["sequence"])
        for _, r in sub.sort_values("sequence").iterrows():
            rows.append({"dataset": "MOT17", "profile": f"L{L}", "sequence": r["sequence"], "K_ms": cost[L]["K"], "c_ms_per_px": cost[L]["c"],
                         "tau_px": cost[L]["tau"], "A_full_px": r["A_full"], "tau_over_A_full": cost[L]["tau"] / r["A_full"]})
    vd = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "03_calibration" / "cost"
    shapes = {640: (352, 640), 960: (544, 960), 1344: (768, 1344)}
    for L, (h, w) in shapes.items():
        fit = json.loads((vd / f"cost_profile_L{L}.json").read_text(encoding="utf-8"))["fit"]
        rows.append({"dataset": "VisDrone (all sequences)", "profile": f"L{L}", "sequence": "–", "K_ms": fit["K_ms"], "c_ms_per_px": fit["c_ms_per_pixel"],
                     "tau_px": fit["tau_pixels"], "A_full_px": h * w, "tau_over_A_full": fit["tau_pixels"] / (h * w)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--source", choices=("shared", "iso"), default="shared",
                    help="shared = fast_* shared-loop runs -> analysis/; iso = one process per method -> analysis_iso/")
    ap.add_argument("--reuse-frames", action="store_true", help="read analysis/per_frame_dependencies.csv.gz instead of the jsonl runs")
    args = ap.parse_args()
    global AN, SOURCE
    SOURCE = args.source
    if SOURCE == "iso":
        AN = MOT / "analysis_iso"
    AN.mkdir(exist_ok=True)
    cost = {}
    for L in PROFILES:
        fit = json.loads((MOT / "03_calibration" / "cost" / f"cost_profile_L{L}.json").read_text(encoding="utf-8"))["fit"]
        cost[L] = {"K": fit["K_ms"], "c": fit["c_ms_per_pixel"], "tau": fit["tau_pixels"]}
    frame_path = AN / "per_frame_dependencies.csv.gz"
    if args.reuse_frames and frame_path.exists():
        frames = pd.read_csv(frame_path)
    else:
        frames = build_frames()
        frames.to_csv(frame_path, index=False)
    fast = pd.read_csv(MOT / "evaluation_summary" / ("evaluation_table_iso.csv" if SOURCE == "iso" else "evaluation_table_fast.csv"))
    fast = fast[fast["method"].isin(METHODS)]
    ra, rb = retention_tables(fast)
    rl = run_level(frames, cost)
    b = binned(frames)
    sp = spearman_table(rl)
    tt = tau_table(cost, frames)
    for name, df in (("retention_calibration_selected.csv", ra), ("retention_posthoc_evaluation.csv", rb), ("run_level_dependencies.csv", rl),
                     ("binned_speedup_dependencies.csv", b), ("spearman_speedup_vs_covariates.csv", sp), ("tau_over_A_full.csv", tt)):
        df.to_csv(AN / name, index=False)
    figs = plot_binned(b, AN) + plot_scatter(rl, AN)
    md = ["# MOT17 retention and dependency analyses (fast merger, evaluation split, "
          + ("one process per method" if SOURCE == "iso" else "shared-loop timings, order-biased") + ")", "",
          "Generated by `experiments/roi_ablation_ext/analyze_mot17_dependencies.py`; see the report §7.8 for interpretation.", "",
          "## Retention A — padding selected on calibration", fmt_md(ra), "", "## Retention B — post hoc on evaluation", fmt_md(rb), "",
          "## τ / A_full", fmt_md(tt, 5), "", "## Spearman correlations (run level: profile × padding × sequence)", fmt_md(sp, 2), "", "## Figures"]
    md += [f"![{f}]({f})" for f in figs]
    (AN / "ANALYSIS.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", AN)


if __name__ == "__main__":
    main()
