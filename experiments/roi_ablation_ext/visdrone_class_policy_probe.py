"""Offline what-if: how do the scored-class sets change FULL mAP on the calibration sequences?

Re-scores existing full-frame detection caches (no inference, nothing written to the caches)
under three class policies, on the same frames and with the same evaluator:
  six         all six project classes scored (what the runs use)
  three_drop  only person/car/truck scored; other classes' GT and detections removed
  three_ign   only person/car/truck scored; bicycle/motorcycle/bus GT become class-less ignore
              regions (a rider's box then no longer turns a person detection into a false positive)
Writes ``class_policy_probe.json`` next to ``--output`` (exclusive).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.visdrone_vid import PROJECT_CLASSES  # noqa: E402
from experiments.roi_ablation_ext.evaluation import ANY_CLASS, evaluate_with_ignores  # noqa: E402

KEEP = ("person", "car", "truck")
MANIFEST = ROOT / "outputs" / "roi_ablation_ext" / "visdrone" / "manifest" / "frames.jsonl"


def load_gt() -> Dict[str, list]:
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {f"{r['video_id']}:{r['frame_index']}": r["gt"] for r in rows if r["split"] == "calibration"}


def frame_gt(gt_rows, policy: str):
    gt: Dict[str, List] = {}
    diff: Dict[str, List] = {}
    for x1, y1, x2, y2, code, _tid, _vis, label in gt_rows:
        name = PROJECT_CLASSES[int(label)] if int(label) > 0 else None
        flag = 1 if int(code) > 0 else 0
        if name is None:
            key = ANY_CLASS
        elif policy != "six" and name not in KEEP:
            if policy == "three_drop":
                continue
            key, flag = ANY_CLASS, 1
        else:
            key = name
        gt.setdefault(key, []).append([x1, y1, x2, y2])
        diff.setdefault(key, []).append(flag)
    return gt, diff


def score(cache: Path, gts: Dict[str, list], policy: str, stride: int):
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[::stride]
    preds, gt_list, diff_list = [], [], []
    for row in rows:
        gt, diff = frame_gt(gts[row["frame_id"]], policy)
        frame_preds: Dict[str, list] = {}
        for det in row["detections"]:
            if policy != "six" and det["class"] not in KEEP:
                continue
            frame_preds.setdefault(det["class"], []).append([*map(float, det["bbox"]), float(det["confidence"])])
        preds.append(frame_preds), gt_list.append(gt), diff_list.append(diff)
    return evaluate_with_ignores(preds, gt_list, diff_list, per_class=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "ROOT"), required=True,
                        help="model label and its output root containing L*/calibration/cache")
    parser.add_argument("--long-side", type=int, nargs="+", default=[640, 960, 1344])
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gts = load_gt()
    result: Dict[str, dict] = {}
    for name, root in args.model:
        for side in args.long_side:
            cache = Path(root) / f"L{side}" / "calibration" / "cache" / "full_detections.jsonl"
            for policy in ("six", "three_drop", "three_ign"):
                out = score(cache, gts, policy, args.frame_stride)
                result[f"{name}/L{side}/{policy}"] = {
                    "mAP50": out["mAP50"], "mAP50_95": out["mAP50_95"], "recall50": out["recall50"],
                    "scored_gt": out["scored_gt"], "per_class_AP50": {k: v["AP50"] for k, v in out["per_class"].items()},
                }
                print(f"{name:9s} L{side:<5d} {policy:10s} mAP50={out['mAP50']:.3f} mAP50:95={out['mAP50_95']:.3f} "
                      f"recall50={out['recall50']:.3f} gt={out['scored_gt']} "
                      + " ".join(f"{k}={v['AP50']:.2f}" for k, v in out["per_class"].items() if k in KEEP), flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
