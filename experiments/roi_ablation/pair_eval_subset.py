"""Create and validate model-specific Stage 02 CA pair-evaluation targets."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = ROOT / "final_experiments" / "01_audit" / "val_manifest.jsonl"
DEFAULT_SOURCE_RUN = ROOT / "outputs" / "roi_ablation" / "02_ca_speedup"
DEFAULT_OUTPUT = (
    ROOT / "experiments" / "roi_ablation" / "subsets" / "ca_pair_eval_800.json"
)

SUBSET_ID = "ca_pair_eval_800"
DEFAULT_MODEL_NAME = "roi_ssd_mobilenet"
EXPECTED_VIDEO_COUNT = 128
EXPECTED_COUNTS = {
    "source_frames": 5064,
    "zero_or_one_roi_frames": 4177,
    "two_or_more_roi_frames": 887,
    "pair_evaluation_frames": 800,
    "multi_roi_periodic_keyframes": 87,
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _frame_id(row):
    return f"{row['video_id']}:{int(row['frame_index'])}"


def select_pair_eval_frames(source_rows, roi_rows, ca_rows, enforce_frozen_counts=True):
    if not (len(source_rows) == len(roi_rows) == len(ca_rows)):
        raise ValueError(
            "Source manifest, tracker ROI cache, and CA log have different row counts"
        )

    selected = []
    zero_or_one_roi_frames = 0
    two_or_more_roi_frames = 0
    multi_roi_periodic_keyframes = 0
    for order, (source, roi, ca) in enumerate(zip(source_rows, roi_rows, ca_rows)):
        frame_id = _frame_id(source)
        if (
            roi.get("frame_id") != frame_id
            or ca.get("frame_id") != frame_id
            or int(roi.get("frame_order_index", -1)) != order
            or int(ca.get("frame_order_index", -1)) != order
        ):
            raise ValueError(f"Frame order or identity mismatch at {frame_id}")
        if roi.get("roi_input_hash") != ca.get("roi_input_hash"):
            raise ValueError(f"CA log does not match tracker ROI cache at {frame_id}")

        candidate_count = int(roi["candidate_roi_count"])
        if int(ca["candidate_roi_count"]) != candidate_count:
            raise ValueError(f"Candidate ROI count mismatch at {frame_id}")
        pair_evaluations = int(ca["cost_candidate_evaluations"])
        forced = bool(roi["forced_full_frame"])
        fallback_reason = str(roi["forced_fallback_reason"])
        if (
            bool(ca["forced_full_frame"]) != forced
            or str(ca["common_forced_fallback_reason"]) != fallback_reason
        ):
            raise ValueError(f"Fallback metadata mismatch at {frame_id}")

        if candidate_count <= 1:
            zero_or_one_roi_frames += 1
            if pair_evaluations:
                raise ValueError(f"CA evaluated ROI pairs with at most one ROI at {frame_id}")
        else:
            two_or_more_roi_frames += 1
            if pair_evaluations:
                if forced:
                    raise ValueError(f"Forced fallback frame has CA pair evaluations: {frame_id}")
                selected.append({
                    "frame_order_index": order,
                    "frame_id": frame_id,
                    "video_id": str(source["video_id"]),
                    "frame_index": int(source["frame_index"]),
                    "image": source["image"],
                    "candidate_roi_count": candidate_count,
                    "cost_candidate_evaluations": pair_evaluations,
                    "roi_input_hash": roi["roi_input_hash"],
                    "forced_full_frame": forced,
                    "forced_fallback_reason": fallback_reason,
                })
            elif forced and fallback_reason == "periodic_keyframe":
                multi_roi_periodic_keyframes += 1
            else:
                raise ValueError(
                    "Multi-ROI frame without pair evaluations is not an expected "
                    f"periodic keyframe: {frame_id}"
                )

    counts = {
        "source_frames": len(source_rows),
        "zero_or_one_roi_frames": zero_or_one_roi_frames,
        "two_or_more_roi_frames": two_or_more_roi_frames,
        "pair_evaluation_frames": len(selected),
        "multi_roi_periodic_keyframes": multi_roi_periodic_keyframes,
    }
    if enforce_frozen_counts and counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Stage 4-aligned subset counts changed from the frozen finding: {counts}"
        )
    return selected, counts


def create_subset_document(
    source_rows,
    roi_rows,
    ca_rows,
    cache_metadata,
    source_manifest_sha256,
    tracker_roi_cache_sha256,
    ca_frames_sha256,
    source_run,
    subset_id=SUBSET_ID,
    model_name=DEFAULT_MODEL_NAME,
    enforce_frozen_counts=True,
):
    if cache_metadata.get("source_manifest_sha256") != source_manifest_sha256:
        raise ValueError("Full cache was generated from a different source manifest")
    if cache_metadata.get("tracker_roi_cache_sha256") != tracker_roi_cache_sha256:
        raise ValueError("Tracker ROI cache checksum differs from its metadata")
    if cache_metadata.get("scope_frames") != len(source_rows):
        raise ValueError("Full cache metadata row count differs from source manifest")

    frames, counts = select_pair_eval_frames(
        source_rows,
        roi_rows,
        ca_rows,
        enforce_frozen_counts=enforce_frozen_counts,
    )
    if not frames:
        raise ValueError("No CA pair-evaluation target frames were found")
    if any(frame["cost_candidate_evaluations"] <= 0 for frame in frames):
        raise ValueError("Subset contains a frame with no CA pair evaluations")
    video_count = len({frame["video_id"] for frame in frames})
    if enforce_frozen_counts and video_count != EXPECTED_VIDEO_COUNT:
        raise ValueError(
            f"Target subset spans {video_count} videos, expected {EXPECTED_VIDEO_COUNT}"
        )

    return {
        "schema_version": 1,
        "subset_id": subset_id,
        "model": model_name,
        "description": (
            "Conditional target subset of frames where Stage 02 CA "
            "performed pair evaluations."
        ),
        "selection_rule": (
            "Select frames from the frozen Stage 4-aligned full run where "
            "candidate_roi_count >= 2, cost_candidate_evaluations > 0, and "
            "forced_full_frame is false."
        ),
        "temporal_policy": (
            "Target frame IDs only. Open-loop evaluation reuses full-stream "
            "cached ROI history. Stateful future stages must process intervening "
            "sequence frames for context and score target frames separately."
        ),
        "source_run": str(Path(source_run).resolve().relative_to(ROOT)),
        "source_manifest": str(SOURCE_MANIFEST.relative_to(ROOT)),
        "source_manifest_sha256": source_manifest_sha256,
        "full_detection_cache_sha256": cache_metadata["full_detection_cache_sha256"],
        "tracker_roi_cache_sha256": tracker_roi_cache_sha256,
        "cost_profile_sha256": cache_metadata.get("cost_profile_sha256"),
        "ca_frames_sha256": ca_frames_sha256,
        "frame_ids_sha256": hashlib.sha256(
            ("\n".join(frame["frame_id"] for frame in frames) + "\n").encode("utf-8")
        ).hexdigest(),
        "frame_count": len(frames),
        "video_count": video_count,
        "source_counts": counts,
        "frames": frames,
    }


def load_subset_document(
    path,
    source_rows,
    source_manifest_sha256,
    tracker_roi_cache_sha256=None,
    ca_frames_sha256=None,
    expected_model=None,
):
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    subset_id = document.get("subset_id")
    if (
        document.get("schema_version") != 1
        or not isinstance(subset_id, str)
        or not subset_id
    ):
        raise ValueError(f"Unsupported target subset manifest: {path}")
    model_name = document.get("model", DEFAULT_MODEL_NAME)
    if expected_model is not None and model_name != expected_model:
        raise ValueError(
            f"Target subset belongs to {model_name!r}, not {expected_model!r}"
        )
    if document.get("source_manifest_sha256") != source_manifest_sha256:
        raise ValueError("Target subset was derived from a different source manifest")
    if (
        tracker_roi_cache_sha256 is not None
        and document.get("tracker_roi_cache_sha256") != tracker_roi_cache_sha256
    ):
        raise ValueError("Target subset was derived from a different tracker ROI cache")
    if (
        ca_frames_sha256 is not None
        and document.get("ca_frames_sha256") != ca_frames_sha256
    ):
        raise ValueError("Target subset was derived from a different CA frame log")

    frames = document.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Target subset must contain at least one frame record")
    frozen_ssd_subset = subset_id == SUBSET_ID and model_name == DEFAULT_MODEL_NAME
    if (
        frozen_ssd_subset
        and len(frames) != EXPECTED_COUNTS["pair_evaluation_frames"]
    ):
        raise ValueError("Frozen SSD target subset must contain exactly 800 frames")
    seen = set()
    previous_order = -1
    for frame in frames:
        order = int(frame["frame_order_index"])
        if order <= previous_order or order >= len(source_rows):
            raise ValueError("Target subset frame order is invalid or not strictly increasing")
        previous_order = order
        source = source_rows[order]
        frame_id = _frame_id(source)
        if (
            frame.get("frame_id") != frame_id
            or str(frame.get("video_id")) != str(source["video_id"])
            or int(frame.get("frame_index")) != int(source["frame_index"])
            or frame.get("image") != source["image"]
        ):
            raise ValueError(f"Target subset frame does not match source manifest: {frame_id}")
        if frame_id in seen:
            raise ValueError(f"Duplicate target subset frame: {frame_id}")
        seen.add(frame_id)
        if (
            int(frame["candidate_roi_count"]) < 2
            or int(frame["cost_candidate_evaluations"]) <= 0
            or frame["forced_full_frame"]
        ):
            raise ValueError(f"Invalid pair-evaluation target frame: {frame_id}")
    frame_ids_sha256 = hashlib.sha256(
        ("\n".join(frame["frame_id"] for frame in frames) + "\n").encode("utf-8")
    ).hexdigest()
    if document.get("frame_ids_sha256") != frame_ids_sha256:
        raise ValueError("Target subset frame-ID checksum is inconsistent")
    if document.get("frame_count") != len(frames):
        raise ValueError("Target subset metadata frame count is inconsistent")
    video_count = len({str(frame["video_id"]) for frame in frames})
    source_counts = document.get("source_counts")
    if (
        not isinstance(source_counts, dict)
        or source_counts.get("source_frames") != len(source_rows)
        or source_counts.get("pair_evaluation_frames") != len(frames)
        or source_counts.get("zero_or_one_roi_frames", 0)
        + source_counts.get("two_or_more_roi_frames", 0) != len(source_rows)
        or source_counts.get("multi_roi_periodic_keyframes", 0)
        + source_counts.get("pair_evaluation_frames", 0)
        != source_counts.get("two_or_more_roi_frames")
        or document.get("video_count") != video_count
    ):
        raise ValueError("Target subset selection counts are inconsistent")
    if frozen_ssd_subset and (
        source_counts != EXPECTED_COUNTS or video_count != EXPECTED_VIDEO_COUNT
    ):
        raise ValueError("Frozen SSD target subset counts differ from the locked finding")
    return document


def filter_rows_to_subset(source_rows, full_cache, roi_cache, subset_document):
    if not (len(source_rows) == len(full_cache) == len(roi_cache)):
        raise ValueError("Source manifest and full cache rows are not aligned")
    source_by_id = {_frame_id(row): row for row in source_rows}
    cache_by_id = {
        full["frame_id"]: (full, roi)
        for full, roi in zip(full_cache, roi_cache)
    }
    if len(source_by_id) != len(source_rows) or len(cache_by_id) != len(full_cache):
        raise ValueError("Source manifest or full cache contains duplicate frame IDs")
    target_frames = subset_document["frames"]
    target_ids = [frame["frame_id"] for frame in target_frames]
    missing_ids = set(target_ids) - set(source_by_id) | (set(target_ids) - set(cache_by_id))
    if missing_ids:
        raise ValueError(
            f"Target subset has frames absent from the full cache: "
            f"{sorted(missing_ids)[:5]}"
        )
    return (
        [source_by_id[frame_id] for frame_id in target_ids],
        [cache_by_id[frame_id][0] for frame_id in target_ids],
        [cache_by_id[frame_id][1] for frame_id in target_ids],
    )


def create_from_run(
    source_run,
    output_path,
    subset_id=SUBSET_ID,
    model_name=DEFAULT_MODEL_NAME,
    enforce_frozen_counts=True,
):
    source_run = Path(source_run).resolve()
    cache_dir = source_run / "cache" / "full"
    metadata_path = cache_dir / "cache_metadata.json"
    roi_path = cache_dir / "tracker_rois.jsonl"
    ca_frames_path = source_run / "evaluation" / "ca_frames.jsonl"
    for required in (SOURCE_MANIFEST, metadata_path, roi_path, ca_frames_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing subset source artifact: {required}")

    cache_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if cache_metadata.get("model") != model_name:
        raise ValueError(
            f"Source cache belongs to {cache_metadata.get('model')!r}, "
            f"not {model_name!r}"
        )
    source_rows = _read_jsonl(SOURCE_MANIFEST)
    roi_rows = _read_jsonl(roi_path)
    ca_rows = _read_jsonl(ca_frames_path)
    document = create_subset_document(
        source_rows,
        roi_rows,
        ca_rows,
        cache_metadata,
        _sha256(SOURCE_MANIFEST),
        _sha256(roi_path),
        _sha256(ca_frames_path),
        source_run,
        subset_id=subset_id,
        model_name=model_name,
        enforce_frozen_counts=enforce_frozen_counts,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(DEFAULT_MODEL_NAME, "yolo26n"),
        default=DEFAULT_MODEL_NAME,
    )
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.model == DEFAULT_MODEL_NAME:
        source_run = args.source_run or DEFAULT_SOURCE_RUN
        output_path = args.output or DEFAULT_OUTPUT
        subset_id = SUBSET_ID
        enforce_frozen_counts = True
    else:
        source_run = args.source_run or ROOT / "outputs" / "roi_ablation" / "02_yolo26n"
        output_path = args.output or (
            ROOT / "experiments" / "roi_ablation" / "subsets"
            / "yolo26n_ca_pair_eval.json"
        )
        subset_id = "ca_pair_eval_yolo26n"
        enforce_frozen_counts = False
    document = create_from_run(
        source_run,
        output_path,
        subset_id=subset_id,
        model_name=args.model,
        enforce_frozen_counts=enforce_frozen_counts,
    )
    print(
        f"Created {document['subset_id']}: {document['frame_count']} frames "
        f"from {document['video_count']} videos at {output_path.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
