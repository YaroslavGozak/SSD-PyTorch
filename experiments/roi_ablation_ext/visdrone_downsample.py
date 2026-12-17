"""Write VisDrone-VID frames at one common size (the smallest shared by the release).

Calibration and evaluation sequences then have the same pixel scale. Every sequence of the
release is exactly 16:9, so this is a uniform downscale (cv2.INTER_AREA, antialiased) to
``dataset.visdrone_vid.PROCESSING_SIZE`` = 1344x756. Frames are stored losslessly (PNG) so the
resize happens exactly once. The original data is only read. The target directory must not
exist (immutable); ``downsample_meta.json`` records sizes, counts and a content hash.

    python -m experiments.roi_ablation_ext.visdrone_downsample
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.visdrone_vid import (  # noqa: E402
    PROCESSING_SIZE,
    frame_size,
    list_sequences,
    sequence_images,
)
from experiments.roi_ablation_ext.mot17_manifest import _git_commit  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("VISDRONE_ROOT", r"E:\Datasets\VisDrone2019-VID-val"))
DEFAULT_OUT = Path(os.environ.get("VISDRONE_DOWNSAMPLED_ROOT", r"E:\Datasets\VisDrone2019-VID-val-1344x756"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    sequences = list_sequences(args.data_root)
    sizes = {name: frame_size(args.data_root, name) for name in sequences}
    shared = (min(w for w, _ in sizes.values()), min(h for _, h in sizes.values()))
    if shared != PROCESSING_SIZE:
        raise SystemExit(f"Smallest shared size {shared} != PROCESSING_SIZE {PROCESSING_SIZE}")
    for name, (w, h) in sizes.items():
        if w * PROCESSING_SIZE[1] != h * PROCESSING_SIZE[0]:
            raise SystemExit(f"{name} ({w}x{h}) is not {PROCESSING_SIZE[0]}:{PROCESSING_SIZE[1]} aspect")
    if args.output_root.exists():
        raise SystemExit(f"Refusing to overwrite {args.output_root}")

    meta = {"sequences": {}}
    for name in sequences:
        out_dir = args.output_root / "sequences" / name
        out_dir.mkdir(parents=True)
        digest = hashlib.sha256()
        images = sequence_images(args.data_root, name)
        for path in images:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Cannot read {path}")
            if tuple(image.shape[1::-1]) != sizes[name]:
                raise ValueError(f"{path} has size {image.shape[1::-1]}, expected {sizes[name]}")
            if sizes[name] != PROCESSING_SIZE:
                image = cv2.resize(image, PROCESSING_SIZE, interpolation=cv2.INTER_AREA)
            target = out_dir / f"{path.stem}.png"
            if not cv2.imwrite(str(target), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Cannot write {target}")
            digest.update(target.read_bytes())
        meta["sequences"][name] = {
            "frames": len(images), "source_size": list(sizes[name]), "content_sha256": digest.hexdigest(),
        }
        print(f"{name}: {len(images)} frames {sizes[name]} -> {PROCESSING_SIZE}", flush=True)
    meta.update({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "source_root": str(args.data_root),
        "processing_size_wh": list(PROCESSING_SIZE),
        "resize": "cv2.INTER_AREA (identity copy for sequences already at the target size)",
        "storage": "PNG, compression level 1 (lossless)",
        "opencv": cv2.__version__,
        "python": platform.python_version(),
        "command": " ".join(sys.argv),
    })
    (args.output_root / "downsample_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
