"""Markdown table generators for the report bundle (reads the bundle's data/ folder only)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def md(headers: List[str], rows: List[List[object]]) -> str:
    def f(v):
        if v is None or v == "":
            return "–"
        if isinstance(v, float):
            return f"{v:.4g}" if abs(v) < 1e-3 or abs(v) >= 1e5 else f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:.1f}"
        return str(v)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(v):
    return float(v) if v not in ("", None) else None


def sequence_table(meta: dict, visdrone: bool) -> str:
    rows = []
    for name, s in meta["sequences"].items():
        base = [name, s["split"], s["frames"], f'{s["width"]}x{s["height"]}', s["gt_scored"]]
        if visdrone:
            cam = s["camera"]["label"] if isinstance(s["camera"], dict) else s["camera"]
            base += [f'{s["source_width"]}x{s["source_height"]}', cam,
                     *(s.get(f"scored_{c}", 0) for c in ("person", "bicycle", "car", "motorcycle", "bus", "truck")),
                     s["ignore_distractor_class"], s["ignore_low_visibility"], s["ignore_not_considered"]]
        else:
            base += [s["camera"], s["fps"], s["ignore_distractor_class"], s["ignore_low_visibility"],
                     s["discarded_other_class"], s["clipped"]]
        rows.append(base)
    if visdrone:
        h = ["sequence", "split", "frames", "processed size", "scored GT", "source size", "camera", "person", "bicycle",
             "car", "motorcycle", "bus", "truck", "ignore: distractor", "ignore: occluded", "ignore: official regions"]
    else:
        h = ["sequence", "split", "frames", "size", "scored GT (pedestrian)", "camera", "fps",
             "ignore: distractor classes", "ignore: vis<0.25", "discarded other class", "clipped boxes"]
    return md(h, rows)


def cost_table(paths: List[Path], label: str) -> str:
    rows = []
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        fit, val = d["fit"], d["validation"]
        full_shape = max(d["shapes"], key=lambda s: s["area"])
        rows.append([label, d["profile"], fit["K_ms"], fit["c_ms_per_pixel"], fit["tau_pixels"], fit["r_squared"],
                     fit["mae_ms"], fit["rmse_ms"], val["mean_abs_relative_error"], val["max_abs_relative_error"],
                     val["largest_shape_relative_error"], f'{full_shape["height"]}x{full_shape["width"]}',
                     full_shape["median_ms"], len(d["shapes"]), d["repetitions_per_shape"]])
    return md(["dataset", "profile", "K (ms)", "c (ms/px)", "τ=K/c (px)", "R²", "MAE (ms)", "RMSE (ms)",
               "valid. mean abs rel err", "valid. max abs rel err", "largest-shape rel err", "largest shape",
               "its median (ms)", "#shapes", "reps/shape"], rows)


def mot17_eval_matrix(table: List[Dict[str, str]], fast: bool = True) -> str:
    out = []
    for prof in sorted({r["profile"] for r in table}, key=int):
        sub = [r for r in table if r["profile"] == prof]
        pads = sorted({int(r["padding"]) for r in sub})
        methods = []
        for r in sub:
            if r["method"] not in methods:
                methods.append(r["method"])
        full = next(r for r in sub if r["method"] == "FULL")
        out.append(f"**L{prof}** — FULL: mAP50 {float(full['mAP50']):.4f}, mean latency {float(full['latency_ms']):.1f} ms "
                   f"(median {float(full['latency_median_ms']):.1f} ms). Cells: `rel mAP50 / mean speed vs FULL (px ratio)`; "
                   + (f"CA and FULL-TECH use the fast merger (primary)." if fast else
                    f"CA and FULL-TECH cells are the *reference-merger* runs (superseded, see §7.6). NONE/PAD/PADP/OVERLAP/FCG are valid.") + "\n")
        rows = []
        for m in methods:
            if m == "FULL":
                continue
            row = [m]
            for p in pads:
                r = next((x for x in sub if x["method"] == m and int(x["padding"]) == p), None)
                row.append("–" if r is None else f'{float(r["rel_mAP50"]):.3f} / {float(r["speed_vs_full"]):.2f}× ({float(r["px_over_full"]):.2f})')
            rows.append(row)
        out.append(md(["method"] + [f"pad {p}" for p in pads], rows))
        out.append("")
    return "\n".join(out)


def fast_estimate_table(rows: List[Dict[str, str]]) -> str:
    return md(["profile", "pad", "method", "FULL (ms)", "recorded (ms)", "estimated (ms)", "recorded speed", "estimated speed",
               "decision ms recorded", "decision ms fast", "seg-count mismatches"],
              [[r["profile"], r["padding"], r["method"], num(r["full_ms"]), num(r["recorded_ms"]), num(r["estimated_ms"]),
                num(r["recorded_speed_vs_full"]), num(r["estimated_speed_vs_full"]), num(r["recorded_formation_ms"]),
                num(r["fast_formation_ms"]), r["segment_count_mismatch_frames"]] for r in rows])


def per_sequence_table(long_rows: List[Dict[str, str]], kind: str = "fast") -> str:
    """Per-sequence ``rel mAP50 / speed vs FULL``; rerun rows replace the superseded base rows."""
    use = [r for r in long_rows if r["slice"].startswith("seq:") and r["run_kind"] == kind and not r.get("superseded_by_rerun")]
    idx = defaultdict(dict)
    for r in use:
        idx[(r["profile"], int(r["padding"]), r["slice"][4:])][r["method"]] = r
    rows = []
    for (prof, pad, seq), ms in sorted(idx.items(), key=lambda kv: (int(kv[0][0][1:]), kv[0][1], kv[0][2])):
        full = ms.get("FULL")
        if not full:
            continue
        row = [prof, pad, seq, num(full["mAP50"]), num(full["latency_mean_ms"])]
        for m in ("OVERLAP", "FCG", "CA", "FULL-TECH"):
            r = ms.get(m)
            row.append("–" if r is None else f'{num(r["mAP50"]) / num(full["mAP50"]):.3f} / {num(full["latency_mean_ms"]) / num(r["latency_mean_ms"]):.2f}×')
        rows.append(row)
    return md(["profile", "pad", "sequence", "FULL mAP50", "FULL ms", "OVERLAP rel/speed", "FCG rel/speed", "CA rel/speed",
               "FULL-TECH rel/speed"], rows)


def breakdown_table(long_rows: List[Dict[str, str]], kind: str = "fast") -> str:
    """Mean per-frame time components (ms) of the primary MOT17 evaluation runs."""
    use = [r for r in long_rows if r["slice"] == "all" and r["run_kind"] == kind and not r.get("superseded_by_rerun")]
    order = ["FULL", "OVERLAP", "FCG", "CA", "FULL-TECH"]
    rows = []
    for r in sorted(use, key=lambda r: (int(r["profile"][1:]), int(r["padding"]), order.index(r["method"]) if r["method"] in order else 9)):
        n = num(r["num_frames"]) or 1
        fb = num(r["fallback_frames"]) or 0
        rows.append([r["profile"], r["padding"], r["method"], num(r["latency_mean_ms"]), num(r["roi_formation_ms_per_frame"]),
                     num(r["preprocessing_ms_per_frame"]), num(r["inference_ms_per_frame"]), num(r["postprocess_ms_per_frame"]),
                     f'{100 * (num(r["roi_formation_ms_per_frame"]) or 0) / (num(r["latency_mean_ms"]) or 1):.1f}%',
                     num(r["tensor_pixels_over_full_frame_input"]), f"{100 * fb / n:.1f}%"])
    return md(["profile", "pad", "method", "mean ms/frame", "formation ms", "preproc ms", "inference ms", "postproc ms",
               "formation share", "px / full", "fallback frames"], rows)


def measured_vs_estimate_table(fast: List[Dict[str, str]], old: List[Dict[str, str]], est: List[Dict[str, str]],
                               long_rows: List[Dict[str, str]]) -> str:
    fi = {(r["profile"], r["padding"], r["method"]): r for r in fast}
    oi = {(r["profile"], r["padding"], r["method"]): r for r in old}
    form = {(r["profile"][1:], r["padding"], r["method"]): num(r["roi_formation_ms_per_frame"]) for r in long_rows
            if r["slice"] == "all" and r["run_kind"] == "fast" and not r.get("superseded_by_rerun")}
    rows = []
    for e in est:
        key = (e["profile"].lstrip("L"), e["padding"], e["method"])
        f, o = fi.get(key), oi.get(key)
        if not f:
            continue
        rows.append([e["profile"], e["padding"], e["method"], num(o["speed_vs_full"]) if o else None,
                     num(e["estimated_speed_vs_full"]), num(f["speed_vs_full"]),
                     num(e["recorded_formation_ms"]), num(e["fast_formation_ms"]), form.get(key)])
    return md(["profile", "pad", "method", "reference merger (measured)", "fast merger (replay estimate)",
               "fast merger (measured)", "formation ms: reference (mean over merger frames)", "formation ms: replay-fast (mean over merger frames)",
               "formation ms: measured fast (mean over ALL frames)"], rows)


def visdrone_cmp_table(long_rows: List[Dict[str, str]]) -> str:
    use = [r for r in long_rows if r["slice"] == "all" and r["run_kind"] == "cmp"]
    idx = defaultdict(dict)
    for r in use:
        idx[(r["profile"], r["conf"], int(r["padding"]))][r["method"]] = r
    rows = []
    for (prof, conf, pad), ms in sorted(idx.items(), key=lambda kv: (int(kv[0][0][1:]), kv[0][1], kv[0][2])):
        full = ms["FULL"]
        row = [prof, conf, pad, num(full["mAP50"]), num(full["latency_mean_ms"])]
        for m in [k for k in ms if k not in ("FULL",)]:
            pass
        names = sorted(k for k in ms if k != "FULL")
        cells = {}
        for m in names:
            r = ms[m]
            cells[m] = f'{num(r["mAP50"]) / num(full["mAP50"]):.3f} / {num(full["latency_mean_ms"]) / num(r["latency_mean_ms"]):.2f}×'
        pads = [m for m in names if m.startswith("PADP")]
        row += [cells.get("FCG", "–"), cells.get("FULL-TECH", "–")] + [cells[m] for m in pads]
        rows.append(row)
    return md(["profile", "conf", "pad", "FULL mAP50", "FULL ms", "FCG rel/speed", "FULL-TECH rel/speed (ref)",
               "PADP canvas 1", "PADP canvas 2", "PADP canvas 3"], rows)


def visdrone_full_perclass(long_rows: List[Dict[str, str]], label: str) -> str:
    seen, rows = set(), []
    for r in long_rows:
        if r["method"] != "FULL" or r["slice"] != "all":
            continue
        if r["profile"] in seen:
            continue
        seen.add(r["profile"])
        rows.append([label, r["profile"], num(r["mAP50"]), num(r["mAP50_95"]), num(r["recall50"]), num(r["latency_mean_ms"]),
                     *(num(r[f"AP50_{c}"]) for c in ("person", "bicycle", "car", "motorcycle", "truck", "bus"))])
    return md(["model", "profile", "mAP50", "mAP50:95", "recall50", "latency (ms)", "AP50 person", "bicycle", "car",
               "motorcycle", "truck", "bus"], sorted(rows, key=lambda r: int(r[1][1:])))


def sweep_table(paths: Dict[str, Path], conf: float = 0.1) -> str:
    rows = []
    for prof, p in paths.items():
        for r in read_csv(p):
            if abs(float(r["conf"]) - conf) > 1e-9:
                continue
            rows.append([prof, r["padding"], num(r["coverage_detectable_gt"]), num(r["mean_roi_union_area_fraction"]),
                         num(r["forced_fraction"]), num(r["none_mAP50"]), num(r["full_mAP50"]), num(r["map_ratio"]),
                         num(r["none_pixel_ratio"]), num(r["none_latency_ms"]), num(r["full_latency_ms"]), r["eligible"]])
    return md(["profile", "pad", "GT coverage (detectable)", "ROI union / frame", "forced-full frac", "NONE mAP50", "FULL mAP50",
               "NONE/FULL mAP", "NONE px / full", "NONE ms", "FULL ms", "eligible"], rows)


def probe_table(path: Path) -> str:
    d = json.loads(path.read_text(encoding="utf-8"))
    return "```json\n" + json.dumps(d, indent=1)[:6000] + "\n```"


def _fnum(v):
    return float(v) if v not in ("", None) else None


def visdrone_iso_matrix(rows: List[Dict[str, str]]) -> str:
    """Isolated-process VisDrone comparison: cells ``rel mAP50 / speed vs FULL``."""
    use = [r for r in rows if r["slice"] == "all"]
    idx = defaultdict(dict)
    for r in use:
        idx[(r["profile"], int(r["padding"]))][r["method"]] = r
    out = []
    for (prof, pad), ms in sorted(idx.items(), key=lambda kv: (int(kv[0][0][1:]), kv[0][1])):
        any_r = next(iter(ms.values()))
        cells = [f'{_fnum(r["rel_mAP50"]):.3f} / {_fnum(r["speed_vs_full"]):.2f}×' for r in (ms[m] for m in ("OVERLAP", "FCG", "CA", "FULL-TECH"))]
        padp = sorted(m for m in ms if m.startswith("PADP"))
        cells += [f'{_fnum(ms[m]["rel_mAP50"]):.3f} / {_fnum(ms[m]["speed_vs_full"]):.2f}×' for m in padp]
        out.append([prof, pad, f'{_fnum(any_r["full_mAP50"]):.3f}', f'{_fnum(any_r["full_latency_mean_ms"]):.1f}'] + cells)
    return md(["profile", "pad", "FULL mAP50", "FULL ms", "OVERLAP", "FCG", "CA", "FULL-TECH", "PADP canvas 1", "PADP canvas 2", "PADP canvas 3"], out)


def visdrone_iso_vs_shared(rows: List[Dict[str, str]]) -> str:
    """Mean speed over the nine paddings: isolated (primary) vs shared-loop (order-biased) vs reference-merger cmp runs."""
    acc = defaultdict(list)
    for r in rows:
        if r["slice"] != "all":
            continue
        acc[(r["profile"], r["method"])].append(r)
    out = []
    for (prof, m), rs in sorted(acc.items(), key=lambda kv: (int(kv[0][0][1:]), kv[0][1])):
        def mean(key):
            v = [_fnum(r[key]) for r in rs if _fnum(r[key]) is not None]
            return f"{sum(v) / len(v):.2f}×" if v else "–"
        sp = [_fnum(r["speed_vs_full"]) for r in rs]
        out.append([prof, m, mean("speed_vs_full"), f"{min(sp):.2f}–{max(sp):.2f}×", mean("shared_loop_speed_vs_full"),
                    mean("reference_cmp_speed_vs_full"), f'{min(_fnum(r["rel_mAP50"]) for r in rs):.3f}–{max(_fnum(r["rel_mAP50"]) for r in rs):.3f}',
                    f'{sum(_fnum(r["formation_ms"]) for r in rs) / len(rs):.2f}'])
    return md(["profile", "method", "isolated: mean speed", "isolated: range", "shared loop: mean speed", "reference merger (cmp): mean speed",
               "rel mAP50 range", "mean formation ms/frame"], out)


def visdrone_iso_retention(rows: List[Dict[str, str]]) -> str:
    """Post hoc (on the same calibration frames): best isolated speed whose rel mAP50 >= threshold."""
    use = [r for r in rows if r["slice"] == "all" and r["method"] in ("OVERLAP", "FCG", "CA", "FULL-TECH")]
    out = []
    for prof in ("L640", "L960", "L1344"):
        for th in (0.95, 0.98, 0.99):
            cells = []
            for m in ("OVERLAP", "FCG", "CA", "FULL-TECH"):
                c = [r for r in use if r["profile"] == prof and r["method"] == m and _fnum(r["rel_mAP50"]) >= th]
                if not c:
                    cells.append("–")
                    continue
                b = max(c, key=lambda r: _fnum(r["speed_vs_full"]))
                cells.append(f'{_fnum(b["speed_vs_full"]):.2f}× (pad {b["padding"]}, rel {_fnum(b["rel_mAP50"]):.3f})')
            out.append([prof, f"{th:.2f}"] + cells)
    return md(["profile", "threshold", "OVERLAP", "FCG", "CA", "FULL-TECH"], out)


def order_effect_table(rows: List[Dict[str, str]]) -> str:
    out = [[r["dataset"], r["point"], r["setting"], r["method"], r["mAP50"], r["latency_mean_ms"], f'{_fnum(r["speed_vs_full"]):.2f}×',
            r["inference_ms_per_forwarded_frame"]] for r in rows]
    return md(["dataset", "point", "timing setting", "method", "mAP50", "mean latency ms", "speed vs FULL", "inference ms per forwarded frame"], out)


def mot17_iso_vs_shared(rows: List[Dict[str, str]]) -> str:
    """MOT17 speed vs FULL per method: one process per method / shared per-frame loop (order-biased)."""
    out = []
    for prof in sorted({r["profile"] for r in rows}, key=int):
        sub = [r for r in rows if r["profile"] == prof and r["method"] != "FULL"]
        body = []
        for pad in sorted({int(r["padding"]) for r in sub}):
            row = [f"pad {pad}"]
            for m in ("OVERLAP", "FCG", "CA", "FULL-TECH"):
                r = next(x for x in sub if int(x["padding"]) == pad and x["method"] == m)
                row.append(f'{float(r["speed_vs_full"]):.2f}× / {float(r["shared_loop_speed_vs_full"]):.2f}×')
            body.append(row)
        out.append(f"**L{prof}** — cells: `own process / shared loop`\n\n" + md(["", "OVERLAP", "FCG", "CA", "FULL-TECH"], body) + "\n")
    return "\n".join(out)


_SB_COND = [("base", "default cache, native shapes"), ("g128", "default cache, 128 grid, pre-warmed"),
            ("bc", "big cache, native shapes"), ("bcpw", "big cache, native shapes, pre-warmed"),
            ("bcg128", "big cache, 128 grid, pre-warmed")]


def shape_bucketing_e2e(rows: List[Dict[str, str]]) -> str:
    """Speed vs FULL (inference ms per forward; rel mAP50) per method and shape / cache condition."""
    out = []
    for method in ("OVERLAP", "FCG", "CA", "FULL-TECH"):
        row = [method]
        for cond, _ in _SB_COND:
            r = next(x for x in rows if x["method"] == method and x["condition"] == cond)
            row.append(f'{float(r["speed_vs_full"]):.2f}× ({float(r["inference_ms_per_forward"]):.0f} ms, {float(r["rel_mAP50"]):.3f})')
        out.append(row)
    return md(["method"] + [f"`{c}`: {label}" for c, label in _SB_COND], out)


def shape_bucketing_replay(default: dict, big: dict) -> str:
    """Detector-only paired replay of the recorded CA crop sequence under several grids."""
    out = []
    for label, data in (("default (1024)", default), ("200 000", big)):
        for grid in data["grids"]:
            info, summ = data["grid_info"][str(grid)], data["summary"][str(grid)]
            out.append([label, "native (32)" if grid == 0 else str(grid), info["distinct_used"], f'{info["pixel_inflation"]:.2f}',
                        f'{summ["median_ms_per_forward"]:.1f}', f'{summ["median_ratio_vs_native_same_round"]:.2f}'])
    return md(["primitive-cache capacity", "crop grid", "distinct shapes", "pixels vs native", "ms per forward (median of rounds)",
               "ratio to native, same round"], out)
