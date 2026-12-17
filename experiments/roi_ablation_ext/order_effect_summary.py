"""Collect the shared-loop vs isolated-process timing diagnostics into one CSV (read-only on run dirs).
Writes ``outputs/roi_ablation_ext/order_effect_diagnostics.csv``."""
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "roi_ablation_ext"
rows = []


def add(ds, point, setting, method, run_dir, method_key, full_ms):
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["methods"][method]["all"]
    fr = [json.loads(l) for l in (run_dir / f"{method_key}_frames.jsonl").open()]
    k = [x for x in fr if x["executed_network_forwards"] > 0]
    rows.append({"dataset": ds, "point": point, "setting": setting, "method": method, "mAP50": round(s["mAP50"], 4),
                 "latency_mean_ms": round(s["latency_mean_ms"], 1), "speed_vs_full": round(full_ms / s["latency_mean_ms"], 3),
                 "inference_ms_per_forwarded_frame": round(st.mean(x["inference_s"] for x in k) * 1000, 1), "run_dir": run_dir.relative_to(ROOT).as_posix()})


v = ROOT / "visdrone/L1344/calibration/runs"
vfull = json.loads((v / "fast_c0.10_p17_stride4/summary.json").read_text())["methods"]["FULL"]["all"]["latency_mean_ms"]
for setting, d, ms in (("shared loop, order CA,FULL-TECH (study run)", "fast_c0.10_p17_stride4", ["CA", "FULL-TECH"]),
                       ("shared loop, order FULL-TECH,CA", "order_ft_ca_c0.10_p17_stride4", ["FULL-TECH", "CA"]),
                       ("shared loop, order CA,FULL-TECH (repeat)", "order_ca_ft_c0.10_p17_stride4", ["CA", "FULL-TECH"]),
                       ("own process", "alone_ca_c0.10_p17_stride4", ["CA"]), ("own process", "alone_ft_c0.10_p17_stride4", ["FULL-TECH"])):
    for m in ms:
        add("VisDrone", "L1344 pad 17 (calibration, stride 4)", setting, m, v / d, m.lower().replace("-", "_"), vfull)
mrun = ROOT / "mot17/L1920/evaluation/runs"
mfull = json.loads((mrun / "fast_c0.10_p12_stride2/summary.json").read_text())["methods"]["FULL"]["all"]["latency_mean_ms"]
for m in ("OVERLAP", "FCG", "CA", "FULL-TECH"):
    key = m.lower().replace("-", "_")
    add("MOT17", "L1920 pad 12 (evaluation, stride 2)", "shared loop (study run)", m, mrun / "fast_c0.10_p12_stride2", key, mfull)
    add("MOT17", "L1920 pad 12 (evaluation, stride 2)", "own process", m, mrun / f"iso_c0.10_p12_stride2_{key}", key, mfull)
with (ROOT / "order_effect_diagnostics.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["dataset"], r["setting"], r["method"], r["latency_mean_ms"], r["speed_vs_full"], r["inference_ms_per_forwarded_frame"])
