"""Prepare an isolated Windows x64 ORT C++ SDK and Python binding from the same CUDA wheel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import sys
import time
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from bop_archives import RangeFile

VERSION = "1.20.0"
WHEEL = "onnxruntime_gpu-1.20.0-cp310-cp310-win_amd64.whl"
URL = (
    "https://files.pythonhosted.org/packages/9a/4d/3ddae2f695d34833eaf61b2aeb23fa152f4c6933d297f58d37dd1536d9ff/"
    + WHEEL
)
DIGEST = "a493361d03b61e3a51f09b47468df02088877ee5a0e65dd9d655c21aeba364a3"
NUGET = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.20.0/microsoft.ml.onnxruntime.1.20.0.nupkg"
SDK_FILES = {
    "include/onnxruntime_c_api.h": "b0176725a7cc6d44c9de973330422433684ae3144e6b300ec2df755a2e6bcf64",
    "include/onnxruntime_cxx_api.h": "fa7f64d7717a0d57bf8fe65d55b80038a476dae2132bd4b9c2eb6119490ef445",
    "include/onnxruntime_cxx_inline.h": "0c53f13b655830c381b559a6841eab2e8e6682d17191844c813eb58834a2be47",
    "include/onnxruntime_float16.h": "f6885fe69ca80eb9c46f2f0b951138bbef81646407705fdf2d6c23aa50ce632e",
    "lib/onnxruntime.lib": "99775efef44710c4fb19e644143491e1ead6a3245f0b6d9065814025d3da891e",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wheel(cache):
    target = cache / WHEEL
    if target.exists() and digest(target) == DIGEST:
        return target
    size, step = 279687523, 1 << 20

    def fetch(start):
        end = min(size, start + step) - 1
        part = cache / f"wheel-{start}.part"
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        for attempt in range(4):
            try:
                with requests.get(
                    URL,
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    params={"ve_range": f"{start}-{end}"},
                    timeout=(15, 60),
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                    ):
                        raise OSError("Unexpected wheel range response")
                    if len(r.content) != end - start + 1:
                        raise OSError("Short wheel range")
                    part.write_bytes(r.content)
                return part
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=12) as pool, target.with_suffix(".partial").open("wb") as f:
        for i, part in enumerate(pool.map(fetch, range(0, size, step))):
            with part.open("rb") as block:
                shutil.copyfileobj(block, f)
            if i % 32 == 0:
                print(f"wheel {i+1} MiB / 267 MiB", flush=True)
    partial = target.with_suffix(".partial")
    if digest(partial) != DIGEST:
        for part in cache.glob("wheel-*.part"):
            part.unlink()
        raise ValueError("PyPI wheel SHA-256 mismatch")
    partial.replace(target)
    for part in cache.glob("wheel-*.part"):
        part.unlink()
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/phase4-packages")
    p.add_argument("--sdk", type=Path, default=ROOT / ".cache/phase4-ort")
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    sdk = args.sdk
    for name in ("include", "lib", "python"):
        (sdk / name).mkdir(parents=True, exist_ok=True)
    # Only headers and the small x64 import library are needed from the multi-platform NuGet.
    if any(not (sdk / name).is_file() or digest(sdk / name) != sha for name, sha in SDK_FILES.items()):
        with RangeFile(NUGET, 108554809) as remote, zipfile.ZipFile(remote) as z:
            for name, sha in SDK_FILES.items():
                member = (
                    "build/native/" + name
                    if name.startswith("include/")
                    else "runtimes/win-x64/native/onnxruntime.lib"
                )
                data = z.read(member)
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError(f"Native SDK fingerprint mismatch: {name}")
                (sdk / name).write_bytes(data)
    with zipfile.ZipFile(wheel(args.cache)) as z:
        for name in z.namelist():
            if not (name.startswith("onnxruntime/") or ".dist-info/" in name):
                continue
            z.extract(name, sdk / "python")
    print(f"ORT {VERSION}, wheel SHA-256 {DIGEST}, SDK {sdk.resolve()}")


if __name__ == "__main__":
    main()
