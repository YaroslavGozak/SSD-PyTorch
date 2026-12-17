"""Shape-bucketing test (report section 7.9): do few, pre-warmed crop shapes remove the first-use cost?

Background. In the shared open-loop loop the method that runs second on identical crop shapes was
up to ~35 % faster per forward than the one that ran first; an isolated process (own warm-up, own
shapes) is as slow as the first-position method. Hypothesis: the first forward of every new
(H, W) pays a one-off cost (oneDNN primitive creation, allocator growth) that a streaming
detector with continuously varying crop shapes keeps paying. Bucketing rounds the crop shape up
to a coarser grid, so the set of possible shapes is small enough to be warmed once, offline.

Two sub-commands (frozen files are never edited; the fork orchestration is monkeypatched):

``probe``  detector-only replay of the crop-shape sequence recorded by an earlier run. One process
           per condition; the same real frame is cropped to each recorded (or bucketed) shape and
           ``run_model_inference`` is timed per forward. Conditions: native shapes (pass 1 =
           cold, pass 2 = replay = every shape seen), bucketed shapes with or without a pre-warm
           of the whole bucket set (the pre-warm is untimed, its cost is reported).
``run``    the normal open-loop ``run`` (all open_loop arguments) with every ROI crop - and the
           merger's cost query - rounded to a ``--bucket-grid`` multiple instead of the model
           stride, optionally after pre-warming all bucket shapes (``--prewarm``).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.roi_ablation import stage02_runner as stage02  # noqa: E402
from experiments.roi_ablation_ext import open_loop  # noqa: E402

Shape = Tuple[int, int]


def bucket_shape(shape: Shape, grid: int, bound: Shape) -> Shape:
    """Round (H, W) up to a multiple of ``grid``; at or above the tensor extent -> the full extent."""
    if grid <= 1:
        return shape
    out = []
    for size, limit in zip(shape, bound):
        target = int(math.ceil(size / grid)) * grid
        out.append(limit if target >= limit else target)
    return int(out[0]), int(out[1])


def bucket_set(grid: int, bound: Shape) -> List[Shape]:
    """Every shape ``bucket_shape`` can produce for this tensor size (what an offline pre-warm covers)."""
    def axis(limit: int) -> List[int]:
        values = list(range(grid, limit, grid))
        values.append(limit)
        return values
    return [(h, w) for h in axis(bound[0]) for w in axis(bound[1])]


def _recorded_shapes(frames_jsonl: Path) -> List[Shape]:
    shapes: List[Shape] = []
    for line in Path(frames_jsonl).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        shapes.extend((int(h), int(w)) for h, w in row["tensor_shapes_hw"])
    return shapes


def _recorded_frames(frames_jsonl: Path) -> List[List[Shape]]:
    out = []
    for line in Path(frames_jsonl).read_text(encoding="utf-8").splitlines():
        shapes = [(int(h), int(w)) for h, w in json.loads(line)["tensor_shapes_hw"]]
        if shapes:
            out.append(shapes)
    return out


def _summ(times_ms: Sequence[float]) -> Dict[str, float]:
    return {"n": len(times_ms), "mean_ms": statistics.fmean(times_ms),
            "median_ms": statistics.median(times_ms), "total_s": sum(times_ms) / 1000.0}


def _forward(detector, crop: torch.Tensor) -> float:
    from tools.helpers.pipeline import run_model_inference
    tic = time.perf_counter()
    run_model_inference(detector, crop.unsqueeze(0).float())
    return (time.perf_counter() - tic) * 1000.0


def probe(args: argparse.Namespace) -> Dict:
    from experiments.roi_ablation_ext.dataset_spec import get_spec
    from experiments.cpu_pilot import run_pilot

    spec = get_spec(args.dataset)
    profile = spec.profile(args.long_side)
    run_pilot._configure_runtime()
    dataset = spec.make_dataset(profile, args.scope, args.manifest or spec.manifest,
                                args.data_root or spec.data_root)
    frame = dataset[0][0].float()
    bound = (int(frame.shape[-2]), int(frame.shape[-1]))
    detector = spec.make_detector(args.weights).eval()
    open_loop.warm_detector(detector, profile)

    native = _recorded_shapes(args.frames)
    if args.max_forwards:
        native = native[: args.max_forwards]
    shapes = [bucket_shape(s, args.grid, bound) for s in native]
    result: Dict = {
        "dataset": args.dataset, "long_side": args.long_side, "frames": str(args.frames),
        "grid": args.grid, "prewarm": bool(args.prewarm), "tensor_hw": list(bound),
        "forwards": len(shapes), "distinct_native": len(set(native)), "distinct_used": len(set(shapes)),
        "pixel_inflation": sum(h * w for h, w in shapes) / sum(h * w for h, w in native),
    }
    with torch.inference_mode():
        if args.prewarm:
            warm = bucket_set(args.grid, bound) if args.grid > 1 else sorted(set(native))
            tic = time.perf_counter()
            for shape in warm:
                crop = frame[:, : shape[0], : shape[1]]
                for _ in range(2):
                    _forward(detector, crop)
            result["prewarm_shapes"] = len(warm)
            result["prewarm_s"] = time.perf_counter() - tic
        if args.frame_twice:
            # shared-loop imitation: per frame, run its shapes, then the same shapes again
            # (method A's forwards, then method B's forwards on the identical crops)
            first, second = [], []
            for shapes_of_frame in _recorded_frames(args.frames):
                for block in (first, second):
                    for shape in shapes_of_frame:
                        shape = bucket_shape(shape, args.grid, bound)
                        block.append(_forward(detector, frame[:, : shape[0], : shape[1]]))
            result["frame_twice"] = {"first_block": _summ(first), "second_block": _summ(second)}
            return result
        passes = []
        seen = set()
        for number in range(1, args.passes + 1):
            times, first_use, same_prev = [], [], []
            previous = None
            for shape in shapes:
                crop = frame[:, : shape[0], : shape[1]]
                ms = _forward(detector, crop)
                times.append(ms)
                first_use.append(shape not in seen)
                same_prev.append(shape == previous)
                previous = shape
                seen.add(shape)
            entry = {"pass": number, **_summ(times)}
            new = [t for t, f in zip(times, first_use) if f]
            old = [t for t, f in zip(times, first_use) if not f]
            if new and old:
                entry["first_occurrence_mean_ms"] = statistics.fmean(new)
                entry["repeat_mean_ms"] = statistics.fmean(old)
                entry["first_occurrences"] = len(new)
            same = [t for t, f in zip(times, same_prev) if f]
            diff = [t for t, f in zip(times, same_prev) if not f]
            entry["same_shape_as_previous_forward"] = len(same)
            if same and diff:
                entry["same_as_previous_mean_ms"] = statistics.fmean(same)
                entry["different_from_previous_mean_ms"] = statistics.fmean(diff)
            passes.append(entry)
        result["passes"] = passes
    return result


def compare(args: argparse.Namespace) -> Dict:
    """Paired, interleaved replay of the recorded sequence under several grids in ONE process.

    Every shape set is pre-warmed first (untimed). Round k then times one full pass per grid in a
    rotated order, so slow drifts of the machine hit every grid alike; ratios are taken within a
    round. Grid 0 = the native recorded shapes."""
    from experiments.roi_ablation_ext.dataset_spec import get_spec
    from experiments.cpu_pilot import run_pilot

    spec = get_spec(args.dataset)
    profile = spec.profile(args.long_side)
    run_pilot._configure_runtime()
    dataset = spec.make_dataset(profile, args.scope, args.manifest or spec.manifest,
                                args.data_root or spec.data_root)
    frame = dataset[0][0].float()
    bound = (int(frame.shape[-2]), int(frame.shape[-1]))
    detector = spec.make_detector(args.weights).eval()
    open_loop.warm_detector(detector, profile)
    native = _recorded_shapes(args.frames)
    if args.max_forwards:
        native = native[: args.max_forwards]
    sequences = {g: [bucket_shape(s, g, bound) for s in native] for g in args.grids}
    result: Dict = {"dataset": args.dataset, "long_side": args.long_side, "frames": str(args.frames),
                    "grids": list(args.grids), "tensor_hw": list(bound), "forwards": len(native),
                    "rounds": args.rounds, "grid_info": {}, "per_round_ms": {str(g): [] for g in args.grids}}
    with torch.inference_mode():
        for g in args.grids:
            warm = bucket_set(g, bound) if g > 1 else sorted(set(native))
            tic = time.perf_counter()
            for shape in warm:
                for _ in range(2):
                    _forward(detector, frame[:, : shape[0], : shape[1]])
            seq = sequences[g]
            result["grid_info"][str(g)] = {
                "distinct_used": len(set(seq)), "prewarm_shapes": len(warm),
                "prewarm_s": time.perf_counter() - tic,
                "pixel_inflation": sum(h * w for h, w in seq) / sum(h * w for h, w in native),
                "consecutive_same_shape": sum(a == b for a, b in zip(seq, seq[1:]))}
        order = list(args.grids)
        for k in range(args.rounds):
            rotated = order[k % len(order):] + order[: k % len(order)]
            for g in rotated:
                times = [_forward(detector, frame[:, : sh[0], : sh[1]]) for sh in sequences[g]]
                result["per_round_ms"][str(g)].append(statistics.fmean(times))
    base = result["per_round_ms"].get("0")
    summary = {}
    for g in args.grids:
        values = result["per_round_ms"][str(g)]
        entry = {"median_ms_per_forward": statistics.median(values), "min": min(values), "max": max(values)}
        if base:
            ratios = [v / b for v, b in zip(values, base)]
            entry["median_ratio_vs_native_same_round"] = statistics.median(ratios)
        summary[str(g)] = entry
    result["summary"] = summary
    return result


def scan(args: argparse.Namespace) -> Dict:
    """Detector-only forward time on a dense (H, W) lattice of stride-32 shapes, shapes visited in
    shuffled order, all pre-warmed; used to see whether time follows pixel count alone or also the
    divisibility of H and W (64 / 128) - i.e. whether 'friendly' shapes are cheaper per pixel."""
    import random
    from experiments.cpu_pilot import run_pilot
    from experiments.roi_ablation_ext.dataset_spec import get_spec

    spec = get_spec(args.dataset)
    profile = spec.profile(args.long_side)
    run_pilot._configure_runtime()
    dataset = spec.make_dataset(profile, args.scope, args.manifest or spec.manifest,
                                args.data_root or spec.data_root)
    frame = dataset[0][0].float()
    detector = spec.make_detector(args.weights).eval()
    open_loop.warm_detector(detector, profile)
    heights = list(range(args.h_min, args.h_max + 1, 32))
    widths = list(range(args.w_min, args.w_max + 1, 32))
    lattice = [(h, w) for h in heights for w in widths]
    times: Dict[Shape, List[float]] = {s: [] for s in lattice}
    rng = random.Random(0)
    with torch.inference_mode():
        for shape in lattice:
            for _ in range(2):
                _forward(detector, frame[:, : shape[0], : shape[1]])
        for _ in range(args.reps):
            order = lattice[:]
            rng.shuffle(order)
            for shape in order:
                times[shape].append(_forward(detector, frame[:, : shape[0], : shape[1]]))
    rows = [{"h": h, "w": w, "px": h * w, "ms": statistics.median(v)} for (h, w), v in times.items()]
    return {"dataset": args.dataset, "long_side": args.long_side, "reps": args.reps, "rows": rows}


# ---------------------------------------------------------------------------
# run: end-to-end open-loop with bucketed crop shapes
# ---------------------------------------------------------------------------

@contextmanager
def bucketed_roi_grid(grid: int):
    """Every place the frozen runner asks for the ROI grid (crop snapping and the merger's cost
    query via ``_effective_shape``) gets ``grid`` instead of the model stride."""
    if grid % 32:
        raise ValueError("bucket grid must be a multiple of the detector stride (32)")
    original = stage02._model_roi_grid
    stage02._model_roi_grid = lambda _model_name: int(grid)
    try:
        yield
    finally:
        stage02._model_roi_grid = original


def run(argv: Sequence[str], grid: int, prewarm: bool) -> None:
    captured: Dict[str, Shape] = {}
    original_make, original_warm = open_loop.make_dataset, open_loop.warm_detector

    def make_dataset(*a, **k):
        dataset = original_make(*a, **k)
        sample = dataset[0][0]
        captured["tensor_hw"] = (int(sample.shape[-2]), int(sample.shape[-1]))
        return dataset

    def warm(detector, profile, repetitions: int = 2):
        original_warm(detector, profile, repetitions)
        if not prewarm:
            return
        bound = captured["tensor_hw"]
        shapes = bucket_set(grid, bound)
        tic = time.perf_counter()
        with torch.inference_mode():
            for shape in shapes:
                batch = torch.zeros((1, 3, *shape), dtype=torch.float32)
                from tools.helpers.pipeline import run_model_inference
                for _ in range(repetitions):
                    run_model_inference(detector, batch)
        print(f"[shape_bucketing] pre-warmed {len(shapes)} bucket shapes (grid {grid}, tensor "
              f"{bound}) in {time.perf_counter() - tic:.1f} s", flush=True)

    open_loop.make_dataset, open_loop.warm_detector = make_dataset, warm
    try:
        with bucketed_roi_grid(grid):
            open_loop.main(["run", *argv])
    finally:
        open_loop.make_dataset, open_loop.warm_detector = original_make, original_warm


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--dataset", default="visdrone")
    p.add_argument("--long-side", type=int, required=True)
    p.add_argument("--scope", default="calibration")
    p.add_argument("--frames", type=Path, required=True, help="recorded *_frames.jsonl (tensor_shapes_hw)")
    p.add_argument("--grid", type=int, default=0, help="0 = native shapes")
    p.add_argument("--prewarm", action="store_true")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--frame-twice", action="store_true",
                   help="per frame run its shapes twice in a row (imitates two methods in a shared loop)")
    p.add_argument("--max-forwards", type=int, default=0)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--weights", type=Path, default=open_loop.DEFAULT_WEIGHTS)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--dataset", default="visdrone")
    c.add_argument("--long-side", type=int, required=True)
    c.add_argument("--scope", default="calibration")
    c.add_argument("--frames", type=Path, required=True)
    c.add_argument("--grids", type=int, nargs="+", default=[0, 64, 128, 256])
    c.add_argument("--rounds", type=int, default=6)
    c.add_argument("--max-forwards", type=int, default=0)
    c.add_argument("--manifest", type=Path, default=None)
    c.add_argument("--data-root", type=Path, default=None)
    c.add_argument("--weights", type=Path, default=open_loop.DEFAULT_WEIGHTS)
    c.add_argument("--out", type=Path, required=True)
    sc = sub.add_parser("scan")
    sc.add_argument("--dataset", default="visdrone")
    sc.add_argument("--long-side", type=int, required=True)
    sc.add_argument("--scope", default="calibration")
    sc.add_argument("--h-min", type=int, default=384)
    sc.add_argument("--h-max", type=int, default=768)
    sc.add_argument("--w-min", type=int, default=768)
    sc.add_argument("--w-max", type=int, default=1344)
    sc.add_argument("--reps", type=int, default=5)
    sc.add_argument("--manifest", type=Path, default=None)
    sc.add_argument("--data-root", type=Path, default=None)
    sc.add_argument("--weights", type=Path, default=open_loop.DEFAULT_WEIGHTS)
    sc.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="open_loop run with bucketed crops; remaining args go to open_loop run")
    r.add_argument("--bucket-grid", type=int, required=True)
    r.add_argument("--prewarm", action="store_true")
    args, rest = parser.parse_known_args(argv)
    if args.command in ("probe", "compare", "scan"):
        result = {"probe": probe, "compare": compare, "scan": scan}[args.command](args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    else:
        run(rest, args.bucket_grid, args.prewarm)


if __name__ == "__main__":
    main()
