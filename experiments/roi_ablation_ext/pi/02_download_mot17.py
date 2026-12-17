"""Step 4 - get the MOT17 data this study needs (7 FRCNN sequences, ~0.9 GB) and verify it.  Standard library only.

The official archive MOT17.zip is 5.9 GB (train+test, DPM/FRCNN/SDP). The server supports HTTP range requests, so this
script reads the zip's index remotely and downloads ONLY the needed members (img1/*.jpg, gt/gt.txt, seqinfo.ini of
MOT17-02/04/05/09/10/11/13-FRCNN). Resumable: finished files are skipped.

    python experiments/roi_ablation_ext/pi/02_download_mot17.py                  # download + verify
    python experiments/roi_ablation_ext/pi/02_download_mot17.py --list-only      # show what would be fetched
    python experiments/roi_ablation_ext/pi/02_download_mot17.py --verify-only    # check an existing folder
    python experiments/roi_ablation_ext/pi/02_download_mot17.py --zip /path/MOT17.zip   # extract from a full local zip
    python experiments/roi_ablation_ext/pi/02_download_mot17.py --sequences MOT17-05 MOT17-11   # subset

Destination: $PI_BASE/data/MOT17/train (override with --dest or MOT17_ROOT). Afterwards every file is checked
against the file list and sizes of the dataset used on the desktop (fingerprints below). Use the dataset only
for research per the MOTChallenge terms (https://motchallenge.net).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import os
import re
import sys
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

URL = "https://motchallenge.net/data/MOT17.zip"
ALL = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
# sequence -> (files, bytes, sha256 of the sorted "relative/path size" lines) on the desktop copy
EXPECTED: Dict[str, Tuple[int, int, str]] = {
    "MOT17-02": (602, 106565725, "deb9927179236116e79048f69f95c7da701d986c313c1fc36f88c8ea03e3eaf7"),
    "MOT17-04": (1052, 248123438, "af6c4205eed50e9c8ecc4292cd02f32b2eafe06781daa9fbdfbb8da251373607"),
    "MOT17-05": (839, 31005081, "458a5ce2465c48c966f31fd90f1401a720924851a1fd53cc32deff6386b6f7d3"),
    "MOT17-09": (527, 110756767, "dfdbdd00030e7748b3d7a230580690909af40de826ad243fc21505d2cda768ce"),
    "MOT17-10": (656, 90180319, "1d014e2230d3ba2b7385bf9846467017840434ec0c2f1edf0e53237c27ece4e6"),
    "MOT17-11": (902, 127676658, "d0675195430adec880d7d71fc27b72e282140bc357f42d8ff2bf68b59f996200"),
    "MOT17-13": (752, 175950361, "2fed2bd118e89df513d5db5e847bad883e360b0c7a55e7d9581ca37657097199"),
}
MEMBER = re.compile(r"(?:^|/)(MOT17-(\d\d)-FRCNN)/(img1/[^/]+\.jpg|gt/gt\.txt|seqinfo\.ini)$")


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (one persistent connection, 1 MiB block cache)."""

    BLOCK = 1 << 20

    def __init__(self, url: str):
        self.url = url
        parts = urllib.parse.urlsplit(url)
        self.host, self.path = parts.netloc, parts.path + (f"?{parts.query}" if parts.query else "")
        self.https = parts.scheme == "https"
        self.conn: Optional[http.client.HTTPConnection] = None
        self.pos = 0
        self.cache: Dict[int, bytes] = {}
        self.requests = 0
        self.bytes_fetched = 0
        self.size = self._probe()

    def _connect(self) -> http.client.HTTPConnection:
        if self.conn is None:
            cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
            self.conn = cls(self.host, timeout=60)
        return self.conn

    def _get(self, start: int, end: int) -> Tuple[int, bytes, Dict[str, str]]:
        last: Optional[Exception] = None
        for attempt in range(6):
            try:
                conn = self._connect()
                conn.request("GET", self.path, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                                         "User-Agent": "roi-ablation-pi/1.0"})
                response = conn.getresponse()
                body = response.read()
                headers = {k.lower(): v for k, v in response.getheaders()}
                if response.status in (301, 302, 303, 307, 308) and headers.get("location"):
                    target = urllib.parse.urlsplit(urllib.parse.urljoin(self.url, headers["location"]))
                    self.host, self.path = target.netloc, target.path + (f"?{target.query}" if target.query else "")
                    self.https = target.scheme == "https"
                    self.conn = None
                    continue
                self.requests += 1
                return response.status, body, headers
            except (OSError, http.client.HTTPException) as error:
                last = error
                self.conn = None
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"HTTP range request failed after retries: {last}")

    def _probe(self) -> int:
        status, body, headers = self._get(0, 0)
        if status != 206:
            raise RuntimeError(f"server did not honour range requests (HTTP {status}); use --zip with a full download")
        return int(headers["content-range"].rsplit("/", 1)[1])

    # io.RawIOBase interface -------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, index: int) -> bytes:
        if index not in self.cache:
            start = index * self.BLOCK
            end = min(start + self.BLOCK, self.size) - 1
            status, body, _ = self._get(start, end)
            if status != 206 or len(body) != end - start + 1:
                raise RuntimeError(f"unexpected range response: HTTP {status}, {len(body)} bytes for {end - start + 1}")
            self.bytes_fetched += len(body)
            if len(self.cache) >= 6:
                self.cache.pop(next(iter(self.cache)))
            self.cache[index] = body
        return self.cache[index]

    def read(self, size: int = -1) -> bytes:
        if size < 0 or self.pos + size > self.size:
            size = self.size - self.pos
        chunks, remaining = [], size
        while remaining > 0:
            index, inner = divmod(self.pos, self.BLOCK)
            piece = self._block(index)[inner:inner + remaining]
            chunks.append(piece)
            self.pos += len(piece)
            remaining -= len(piece)
        return b"".join(chunks)

    def readinto(self, buffer) -> int:  # zipfile uses read(); kept for completeness
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def wanted_members(archive: zipfile.ZipFile, sequences: List[str]) -> List[Tuple[zipfile.ZipInfo, str]]:
    found = []
    for info in archive.infolist():
        match = MEMBER.search(info.filename)
        if match and not info.is_dir() and f"MOT17-{match.group(2)}" in sequences:
            found.append((info, f"{match.group(1)}/{match.group(3)}"))
    found.sort(key=lambda item: item[0].header_offset)  # sequential reads
    return found


def extract(archive: zipfile.ZipFile, members, dest: Path, source) -> None:
    total = sum(info.file_size for info, _ in members)
    done, started, skipped = 0, time.time(), 0
    for count, (info, rel) in enumerate(members, 1):
        target = dest / rel
        if target.is_file() and target.stat().st_size == info.file_size:
            done += info.file_size
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        with archive.open(info) as src, part.open("wb") as out:  # CRC is verified at the end of the stream
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        part.replace(target)
        done += info.file_size
        if count % 100 == 0 or count == len(members):
            rate = (done / 1e6) / max(time.time() - started, 1e-6)
            print(f"  {count}/{len(members)} files, {done / 1e6:.0f}/{total / 1e6:.0f} MB, {rate:.1f} MB/s "
                  f"(requests {getattr(source, 'requests', '-')})", flush=True)
    print(f"extracted {len(members) - skipped} files, {skipped} already present")


def verify(dest: Path, sequences: List[str]) -> bool:
    ok = True
    for seq in sequences:
        files, size, fingerprint = EXPECTED[seq]
        base = dest / f"{seq}-FRCNN"
        lines = []
        for sub in ("img1", "gt"):
            folder = base / sub
            if folder.is_dir():
                lines += [f"{seq}-FRCNN/{sub}/{p.name} {p.stat().st_size}" for p in folder.iterdir()
                          if p.is_file() and not p.name.endswith(".part")]
        info = base / "seqinfo.ini"
        if info.is_file():
            lines.append(f"{seq}-FRCNN/seqinfo.ini {info.stat().st_size}")
        lines.sort()
        digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
        total = sum(int(line.rsplit(" ", 1)[1]) for line in lines)
        good = digest == fingerprint and len(lines) == files and total == size
        ok &= good
        print(f"[{'OK' if good else 'FAIL'}] {seq}: {len(lines)}/{files} files, {total}/{size} bytes")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[3]
    base = Path(os.environ["PI_BASE"]).expanduser() if os.environ.get("PI_BASE") else (
        root.parent if root.name == "repo" else Path.home() / "object-detection")
    parser.add_argument("--dest", type=Path, default=Path(os.environ.get("MOT17_ROOT", base / "data" / "MOT17" / "train")))
    parser.add_argument("--sequences", nargs="+", default=ALL, choices=ALL)
    parser.add_argument("--zip", type=Path, default=None, help="extract from a local MOT17.zip instead of the network")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        sys.exit(0 if verify(args.dest, args.sequences) else 1)

    source = args.zip if args.zip else HttpRangeFile(args.url)
    if not args.zip:
        print(f"{args.url}: {source.size / 1e9:.2f} GB, range requests OK")
    archive = zipfile.ZipFile(source)
    members = wanted_members(archive, args.sequences)
    per_seq: Dict[str, int] = {}
    for info, rel in members:
        per_seq[rel.split("/")[0]] = per_seq.get(rel.split("/")[0], 0) + 1
    print(f"{len(members)} files / {sum(i.file_size for i, _ in members) / 1e6:.0f} MB to fetch -> {args.dest}: {per_seq}")
    if args.list_only:
        return
    args.dest.mkdir(parents=True, exist_ok=True)
    extract(archive, members, args.dest, source)
    if not args.zip:
        print(f"network: {source.bytes_fetched / 1e6:.0f} MB in {source.requests} requests")
    sys.exit(0 if verify(args.dest, args.sequences) else 1)


if __name__ == "__main__":
    main()
