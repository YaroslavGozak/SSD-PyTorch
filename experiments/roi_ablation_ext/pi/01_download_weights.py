"""Step 3 - download the COCO yolo26n weights and verify them.  Standard library only.

    python experiments/roi_ablation_ext/pi/01_download_weights.py [--dest PATH] [--from-file PATH]

Default destination: $PI_BASE/models/yolo26n/yolo26n.pt (the runbook layout). The file is checked against the
sha256 of the weights that produced every desktop result. If the download is blocked, copy the file from the
desktop (experiments/roi_ablation_ext/weights/yolo26n.pt) with scp/rsync and run this script with --from-file.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
SIZE = 5544453


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def default_dest() -> Path:
    import os
    if os.environ.get("PI_WEIGHTS"):
        return Path(os.environ["PI_WEIGHTS"]).expanduser()
    root = Path(__file__).resolve().parents[3]
    base = Path(os.environ["PI_BASE"]).expanduser() if os.environ.get("PI_BASE") else (
        root.parent if root.name == "repo" else Path.home() / "object-detection")
    return base / "models" / "yolo26n" / "yolo26n.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dest", type=Path, default=default_dest())
    parser.add_argument("--from-file", type=Path, default=None, help="use a copy transferred from the desktop")
    args = parser.parse_args()
    dest: Path = args.dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and sha256(dest) == SHA256:
        print(f"already present and verified: {dest}")
        return
    part = dest.with_suffix(".pt.part")
    if args.from_file:
        shutil.copyfile(args.from_file, part)
    else:
        print(f"downloading {URL}")
        request = urllib.request.Request(URL, headers={"User-Agent": "roi-ablation-pi/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    actual = sha256(part)
    if actual != SHA256 or part.stat().st_size != SIZE:
        print(f"FAIL: checksum mismatch\n  expected {SHA256} ({SIZE} bytes)\n  actual   {actual} "
              f"({part.stat().st_size} bytes)\nThe partial file is left at {part} for inspection.", file=sys.stderr)
        sys.exit(1)
    part.replace(dest)
    print(f"OK: {dest}  sha256 {actual}")


if __name__ == "__main__":
    main()
