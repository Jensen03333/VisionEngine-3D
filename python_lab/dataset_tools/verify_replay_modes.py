"""Exercise the single-instance, unlabeled replay and failed-publication paths of the CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--replay", required=True, type=Path)
    args = p.parse_args()
    manifest = json_file(ROOT / "datasets/phase1_manifest.json")
    scene = args.dataset / manifest["scene"]
    frame_id, index = 2, 3
    name = f"{frame_id:06d}"
    reference = json_file(args.replay / "summary.json")
    baseline = args.replay / reference["cloud_directory"] / name
    selected, = [f for f in reference["frames"] if f["frame_id"] == frame_id]
    common = [str(args.engine.resolve()), "--config", str(ROOT / "config")]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        out, unlabeled = work / "out", work / "unlabeled"
        published = out / "summary.json"
        def run(*opts, succeeds=True):
            proc = subprocess.run(common + list(map(str, opts)) + ["--output", str(out)],
                                  capture_output=True, text=True)
            if (proc.returncode == 0) != succeeds:
                raise RuntimeError(f"Unexpected return {proc.returncode}: {proc.stdout} {proc.stderr}")

        run("--dataset", args.dataset, "--frame", frame_id, "--instance", index)
        single = json_file(published)
        instance, = single["frames"][0]["instances"]
        if instance != selected["instances"][index]:
            raise ValueError("Single-instance and full replay annotation disagree")
        first_dir = out / single["cloud_directory"] / name
        names = ["raw.ply", "clean.ply", "flying.pgm"]
        local_name = f"instance_{index:06d}_obj_{instance['object_id']:06d}.ply"
        for entry in names + [local_name]:
            if fingerprint(first_dir / entry) != fingerprint(baseline / entry):
                raise ValueError(f"Single-frame payload mismatch: {entry}")

        for band in ("rgb", "depth"):
            (unlabeled / band).mkdir(parents=True)
            shutil.copyfile(scene / band / (name + ".png"), unlabeled / band / (name + ".png"))
        camera = json_file(scene / "scene_camera.json")[str(frame_id)]
        (unlabeled / "scene_camera.json").write_text(json.dumps({str(frame_id): camera}))
        run("--dataset", work, "--scene", unlabeled, "--scene-only")
        second = json_file(published)
        f, = second["frames"]
        if second["models"] or f["instances"] or f["counts"] != selected["counts"]:
            raise ValueError("Unlabeled result changed")
        second_dir = out / second["cloud_directory"] / name
        for entry in names:
            if fingerprint(second_dir / entry) != fingerprint(baseline / entry):
                raise ValueError(f"Unlabeled geometry mismatch: {entry}")
        prior = fingerprint(published)
        run("--dataset", args.dataset, "--frame", frame_id, "--instance", 999, succeeds=False)
        if fingerprint(published) != prior or not (first_dir / local_name).is_file():
            raise ValueError("Failed replay damaged a published result")
    print("Single-instance and unlabeled replay matched full replay byte for byte. Failure preserved the last summary.")


if __name__ == "__main__":
    main()
