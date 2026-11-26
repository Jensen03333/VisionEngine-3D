"""Recover and SHA-256 verify the original USDA DS1 captures and public reference poses."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import requests

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = {"reference_camera.txt": "cali.txt", "reference_axzb.txt": "rwhe_AA_RPI/transformations.txt"}


def request(url, **kwargs):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(12, 90), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(folder, archive):
    spec = json.loads((ROOT / "datasets/phase2_manifest.json").read_text(encoding="utf-8"))
    missing = {
        name
        for name, h in spec["files"].items()
        if not (folder / name).is_file() or digest((folder / name).read_bytes()) != h
    }
    if missing:
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as staging:
            staging = Path(staging)

            def store(name, data):
                if digest(data) != spec["files"][name]:
                    raise ValueError(f"Input checksum mismatch: {name}")
                path = staging / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)

            if missing - REFERENCES.keys():
                if archive is None:
                    archive = staging / "DS1.zip"
                    archive.write_bytes(
                        request(spec["archive_url"], params={"visionengine": "ds1-v1"}).content
                    )
                if digest(archive.read_bytes()) != spec["archive_sha256"]:
                    raise ValueError("USDA DS1.zip checksum mismatch")
                with ZipFile(archive) as source:
                    for name in sorted(missing - REFERENCES.keys()):
                        store(name, source.read("DS1/" + name))
            for name in sorted(missing & REFERENCES.keys()):
                path = "testdata/cv/robot_world_hand_eye_calibration/" + REFERENCES[name]
                response = request(
                    "https://api.github.com/repos/opencv/opencv_extra/contents/" + path,
                    params={"ref": spec["reference_revision"]},
                )
                store(name, base64.b64decode(response.json()["content"]))
            for name in sorted(missing):
                dest = folder / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging / name, dest)
    print(
        f"Verified {len(spec['files'])} DS1 files, including {len(spec['image_ids'])} physical robot captures."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "datasets/raw/phase2_ds1")
    parser.add_argument("--archive", type=Path, help="Existing original DS1.zip")
    args = parser.parse_args()
    fetch(args.out, args.archive)
