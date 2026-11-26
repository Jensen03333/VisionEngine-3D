"""Materialize the fixed Phase 3 T-LESS subset from official ZIPs or bounded HTTPS ranges."""
import argparse
import hashlib
import json
import os
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from bop_archives import ARCHIVES, RangeFile

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets/raw/tless_phase3"
OBJECTS = (19, 20, 22, 23, 24)
# The stride is applied to sorted BOP19 IDs, never used to split one acquisition.
SCENES = {"train": {1: 4, 8: 1, 13: 1}, "val": {4: 4, 10: 1},
          "test": {12: 4, 14: 1, 19: 1}}
REVISION = ARCHIVES["tless"][0]
SOURCES = {"test_primesense": ARCHIVES["tless"][1]["test"],
           "train_primesense": ("tless_train_primesense.zip", 2486152818)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_digest(files):
    h = hashlib.sha256()
    for name, value in sorted(files.items()):
        h.update(f"{name} {value}\n".encode())
    return h.hexdigest()


def select_members(index, prefix):
    groups = ({s: 17 for s in OBJECTS} if prefix == "train_primesense"
              else {s: step for split in SCENES.values() for s, step in split.items()})
    selected = []
    for scene, stride in groups.items():
        base = f"{prefix}/{scene:06d}/"
        rgb = sorted(n for n in index if n.startswith(base + "rgb/") and n.endswith(".png"))[::stride]
        if not rgb:
            raise ValueError(f"Missing images in {base}")
        frames = {Path(n).stem for n in rgb}
        selected.extend(rgb)
        selected.extend(base + f for f in ("scene_gt.json", "scene_gt_info.json"))
        selected.extend(n for n in index if n.startswith(base + "mask_visib/") and
                        Path(n).stem.partition("_")[0] in frames)
    return selected


def atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_range(url, start, end, size):
    for attempt in range(4):
        try:
            with requests.get(url, params={"ve_range": f"{start}-{end-1}"},
                              headers={"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"},
                              timeout=(12, 60), stream=True) as response:
                expected = f"bytes {start}-{end-1}/{size}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Expected {expected}, HTTP {response.status_code}")
                data = response.content
                if len(data) != end - start:
                    raise OSError("Incomplete byte range")
                return data
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def materialize(prefix, folder, archives):
    name, size = SOURCES[prefix]
    url = f"https://huggingface.co/datasets/bop-benchmark/tless/resolve/{REVISION}/{name}"
    source = (archives / name).open("rb") if archives else RangeFile(url, size)
    with source, zipfile.ZipFile(source) as z:
        index = {i.filename: i for i in z.infolist()}
        selected = select_members(index, prefix)
        missing = []
        for n in selected:
            i, path = index[n], folder / n
            if path.is_file() and path.stat().st_size == i.file_size and zlib.crc32(path.read_bytes()) == i.CRC:
                continue
            if archives:
                atomic_bytes(path, z.read(n))
            else:
                missing.append(i)
        # Each block ends at the following local header. Takes the ZIP extra fields into account.
        order = sorted(index.values(), key=lambda i: i.header_offset)
        ends = {i.filename: j.header_offset for i, j in zip(order, order[1:])}
        ends[order[-1].filename] = z.start_dir
    blocks = []
    for i in sorted(missing, key=lambda entry: entry.header_offset):
        end = ends[i.filename]
        if (not blocks or i.header_offset - blocks[-1][1] > 144 * 1024 or
                end - blocks[-1][0] > 2 * 1024 * 1024):
            blocks.append([i.header_offset, end, [i]])
        else:
            blocks[-1][1] = end
            blocks[-1][2].append(i)

    def extract(block):
        start, end, members = block
        data = fetch_range(url, start, end, size)
        for entry in members:
            pos = entry.header_offset - start
            if data[pos:pos + 4] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP local header")
            n, extra = struct.unpack_from("<HH", data, pos + 26)
            if data[pos + 30:pos + 30 + n].decode("ascii") != entry.filename:
                raise ValueError("ZIP index/member mismatch")
            pos += 30 + n + extra
            content = data[pos:pos + entry.compress_size]
            if entry.compress_type == zipfile.ZIP_DEFLATED:
                content = zlib.decompress(content, -15)
            elif entry.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Unsupported archive compression")
            if len(content) != entry.file_size or zlib.crc32(content) != entry.CRC:
                raise ValueError(f"Corrupt {entry.filename}")
            atomic_bytes(folder / entry.filename, content)

    print(f"{name}: {len(selected)} members, {len(blocks)} ranges, "
          f"{sum(b-a for a,b,_ in blocks)/1e6:.1f} MB to fetch", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n, _ in enumerate(pool.map(extract, blocks), 1):
            if n % 40 == 0:
                print(f"{name}: {n}/{len(blocks)} ranges", flush=True)
    return {n: digest(folder / n) for n in selected}


def verify(folder):
    manifest = json.loads((folder / "sources.json").read_text(encoding="utf8"))
    if manifest["revision"] != REVISION:
        raise ValueError("Unexpected T-LESS revision")
    files = manifest["files"]
    pattern = r"(?:test|train)_primesense/\d{6}/(?:scene_gt(?:_info)?\.json|(?:rgb/\d{6}|mask_visib/\d{6}_\d{6})\.png)"
    if not files or not all(re.fullmatch(pattern, n) and digest(folder / n) == h for n, h in files.items()):
        raise ValueError("Raw subset hash mismatch")
    fingerprint = dataset_digest(files)
    lock = ROOT / "datasets/phase3_sources.json"
    if lock.is_file() and fingerprint != json.loads(lock.read_text(encoding="utf8"))["sha256"]:
        raise ValueError("Subset differs from the published source fingerprint")
    return {"revision": REVISION, "files": len(files), "sha256": fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW)
    parser.add_argument("--archives", type=Path, help="Directory containing the two official ZIPs")
    args = parser.parse_args()
    index = args.out / "sources.json"
    if index.is_file():
        try:
            print("Verified cached inputs", verify(args.out))
            return
        except (OSError, ValueError, KeyError) as error:
            print("Rechecking archive members:", error, flush=True)
    files = {}
    for prefix in SOURCES:
        files.update(materialize(prefix, args.out, args.archives))
    atomic_bytes(index, json.dumps({"revision": REVISION, "files": files}, indent=2,
                                  sort_keys=True).encode("utf8"))
    print("Verified inputs", verify(args.out), flush=True)


if __name__ == "__main__":
    main()
