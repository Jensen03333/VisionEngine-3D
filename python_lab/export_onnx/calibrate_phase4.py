"""Estimate decision margins exclusively on the Phase 3 validation split, before replaying the test split."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from fetch_phase3 import digest
from prepare_phase3 import read_json, save_json, verify_prepared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("build", "manifest", "dataset", "reports"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--captures", type=Path, help="Reuse a native validation capture from this run")
    p.add_argument(
        "--write", action="store_true", help="Publish validation-derived settings beside the model manifest"
    )
    a = p.parse_args()
    release = read_json(a.manifest)
    verify_prepared(a.dataset, ["val"])
    paths = (a.dataset / "val.txt").read_text().splitlines()
    n = len(release["objects"])
    with TemporaryDirectory(dir=a.build, prefix="calibrate-precision-") as temp:
        folder = a.captures or Path(temp)
        if not a.captures:
            for mode in ("cuda-fp32", "cuda-fp16"):
                subprocess.run(
                    [
                        a.build / "run_seg_benchmark.exe",
                        a.manifest,
                        mode,
                        a.dataset / "val.txt",
                        folder / (mode + ".jsonl"),
                        "0",
                        "--dump",
                        folder / mode,
                    ],
                    check=True,
                )

        def heads(i):
            return [
                np.fromfile(folder / mode / f"{i}.head", dtype="<f4").reshape(4 + n + 32, -1)
                for mode in ("cuda-fp32", "cuda-fp16")
            ]

        scores = []
        for i in range(len(paths)):
            s, h = heads(i)
            scores.append(float(np.max(np.abs(s[4 : 4 + n] - h[4 : 4 + n]))))
        # Round outwards on the [0.5,1) binary16 probability grid.
        score_band = math.ceil(max(scores) * 2048) / 2048
        edges = []
        for i in range(len(paths)):
            s, h = heads(i)
            eligible = (
                np.maximum(s[4 : 4 + n], h[4 : 4 + n]).max(axis=0)
                >= release["validation_confidence"] - score_band
            )
            delta = s[:4, eligible].astype(float) - h[:4, eligible]
            # max(|dc-dw/2|, |dc+dw/2|) = |dc|+|dw|/2, independently on both axes.
            edges.append(float((np.abs(delta[:2]) + np.abs(delta[2:]) / 2).max()) if eligible.any() else 0.0)
    edge_px = max(0.5, math.ceil(max(edges) * 2) / 2)
    policy = dict(
        fp32_sha256=release["graphs"]["fp32"]["sha256"],
        fp16_sha256=release["graphs"]["fp16"]["sha256"],
        validation_list_sha256=digest(a.dataset / "val.txt"),
        validation_frames=len(paths),
        confidence=release["validation_confidence"],
        edge_radius_px=edge_px,
        score_radius=score_band,
    )
    target = a.manifest.parent / "phase4_precision.json"
    if a.write:
        save_json(target, policy)
    elif read_json(target) != policy:
        raise ValueError("Measured validation margins differ from the release policy")
    with (a.reports / "validation-margins.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["validation_image", "max_score_difference", "max_eligible_edge_difference_px"])
        writer.writerows(zip(paths, scores, edges))
    save_json(
        a.reports / "validation-margins.json",
        dict(policy=policy, observed_score_max=max(scores), observed_edge_max_px=max(edges)),
    )
    print(f"{len(paths)} validation frames: score radius {score_band}, edge radius {edge_px} network pixels")


if __name__ == "__main__":
    main()
