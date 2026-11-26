"""Prepare the pinned Windows PCL registration SDK in a project-local prefix."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile


PACKAGES = {
    "pcl-1.14.1-hcec6b29_7": "249ce30377a6e75a00332aba8392f1961f389ee13a79f6b69c30d7a296d73df9",
    "libboost-headers-1.86.0-h57928b3_5": "010d6a8326620357cb644538f6b6f9d3653415b7e043a1dd648bad4f283551e6",
    "libboost-1.86.0-h9dfe17d_5": "85ad2e31f2e603a74b5276b49a156dba3f137df08c8316b7bc956d791d147696",
    "flann-1.9.2-h8958603_3": "77b5f20ff934e4ea75376310801c72a37d723c143b23f7e486043e38951910a3",
    "lz4-c-1.10.0-h6a83c73_2": "6824e36be0f95ae516dc36dddd18f69cbad0e4e07906fcb10a5f26a8dc471903",
}


def prepare(prefix):
    prefix.mkdir(parents=True, exist_ok=True)
    for name, digest in PACKAGES.items():
        marker = prefix / (name + ".sha256")
        if marker.is_file() and marker.read_text().strip() == digest:
            continue
        with tempfile.TemporaryDirectory(dir=prefix) as tmp:
            tmp = Path(tmp)
            package = tmp / (name + ".conda")
            url = "https://conda.anaconda.org/conda-forge/win-64/" + package.name
            print(f"Fetching {package.name}", flush=True)
            with urlopen(url, timeout=90) as response, package.open("wb") as output:
                shutil.copyfileobj(response, output)
            if hashlib.sha256(package.read_bytes()).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {package.name}")
            with zipfile.ZipFile(package) as archive:
                for section in ("pkg", "info"):
                    payload = tmp / f"{section}-{name}.tar.zst"
                    with archive.open(payload.name) as src, payload.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if section == "pkg":
                        subprocess.run(["tar", "-xf", payload, "-C", prefix, "Library"], check=True)
                    else:
                        metadata = prefix / "metadata" / name
                        metadata.mkdir(parents=True, exist_ok=True)
                        subprocess.run(["tar", "-xf", payload, "-C", metadata], check=True)
            marker.write_text(digest + "\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=Path(".cache/phase6-pcl"))
    prepare(parser.parse_args().sdk.resolve())
