"""Download the three real T-LESS views of scene 14 used by Phase 1."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from bop_archives import ARCHIVES, open_archive

ROOT = Path(__file__).resolve().parents[2]
SCENE = "test_primesense/000014"
VIEWS = (2, 253, 493)
OBJECTS = (19, 20, 22, 23, 24)


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def download(destination, archives=None):
    hashes = {}

    def save(name, data):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[name] = sha256(data).hexdigest()

    with open_archive("tless", "test", archives) as z:
        for stem in ("scene_camera", "scene_gt", "scene_gt_info"):
            name = f"{SCENE}/{stem}.json"
            full = json.loads(z.read(name))
            subset = {str(i): full[str(i)] for i in VIEWS}
            save(name, encoded(subset))
            if stem == "scene_gt":
                counts = {i: len(subset[str(i)]) for i in VIEWS}
        for i in VIEWS:
            names = [f"{SCENE}/{channel}/{i:06d}.png" for channel in ("rgb", "depth")]
            names += [f"{SCENE}/mask_visib/{i:06d}_{j:06d}.png" for j in range(counts[i])]
            for name in names:
                save(name, z.read(name))
    with open_archive("tless", "models", archives) as z:
        info = json.loads(z.read("models_cad/models_info.json"))
        save("models_cad/models_info.json", encoded({str(i): info[str(i)] for i in OBJECTS}))
        for i in OBJECTS:
            name = f"models_cad/obj_{i:06d}.ply"
            save(name, z.read(name))
    return hashes


def verified(folder, hashes):
    return all((folder / name).is_file() and sha256((folder / name).read_bytes()).hexdigest() == digest
               for name, digest in hashes.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "datasets/raw/tless_phase1")
    parser.add_argument("--archives", type=Path, help="Use existing official ZIP files offline")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "datasets/phase1_manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != ARCHIVES["tless"][0]:
        raise ValueError("Manifest and source revisions differ")
    if verified(args.out, manifest["files"]):
        print(f"Verified {len(manifest['files'])} local files in {args.out}")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="bop-", dir=args.out.parent) as staging:
        temp = Path(staging)
        if download(temp, args.archives) != manifest["files"]:
            raise ValueError("Downloaded subset does not match the pinned SHA-256 manifest")
        for name in manifest["files"]:
            target = args.out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp / name, target)
    print(f"Verified {len(manifest['files'])} files in {args.out}")


if __name__ == "__main__":
    main()
