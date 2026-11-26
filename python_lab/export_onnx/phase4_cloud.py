"""Replay BOP with no annotation/CAD files; independently recover the voxels under each predicted mask."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial import cKDTree
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from phase1_cloud import read_cloud
from prepare_phase3 import read_json, save_json
from verify_phase1 import eroded_mask, image, shape_and_normals


def filtered_depth(depth, scale, flying, o):
    z = (depth.astype(float) * scale).astype("f4").astype(float)
    z[(z < o["min_m"]) | (z > o["max_m"]) | flying] = 0
    h, w = z.shape
    r = o["bilateral_radius"]
    pad = np.pad(z, r)
    numerator, total = np.zeros_like(z), np.zeros_like(z)
    for y in range(-r, r + 1):
        for x in range(-r, r + 1):
            v = pad[r + y : r + y + h, r + x : r + x + w]
            dz = v - z
            weight = np.exp(
                -(x * x + y * y) / (2 * o["sigma_spatial_px"] ** 2) - dz**2 / (2 * o["sigma_range_m"] ** 2)
            )
            weight[(v == 0) | (np.abs(dz) > o["jump_m"])] = 0
            numerator += weight * v
            total += weight
    return (
        np.divide(numerator, total, out=np.zeros_like(z), where=(z > 0) & (total > 0))
        .astype("f4")
        .astype(float)
    )


def reference_voxels(mask, depth, k, cfg):
    y, x = np.nonzero(mask & (depth > 0))
    z = depth[y, x]
    yn = (y - k[5]) / k[4]
    xyz = np.column_stack(((x - k[2] - k[1] * yn) / k[0] * z, yn * z, z))
    keep = ((xyz >= cfg["workspace"]["min"]) & (xyz <= cfg["workspace"]["max"])).all(axis=1)
    inside = xyz[keep]
    keys = np.floor(inside / cfg["voxel_m"]).astype("i8")
    cells, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(cells), 3))
    np.add.at(sums, inv, inside)
    return len(z), len(inside), sums / counts[:, None]


def render_cloud(frames, assets):
    fig = plt.figure(figsize=(11.4, 3.8 * len(frames)), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.16, w_pad=0.08, hspace=0.06)
    fig.suptitle("T-LESS scene 14   |   Predicted masks and camera-frame point clouds", fontsize=14)
    grid = fig.add_gridspec(len(frames), 2, width_ratios=(1.12, 1))
    palette = np.array(plt.get_cmap("tab10").colors)
    for r, (idx, rgb, instances) in enumerate(frames):
        left = fig.add_subplot(grid[r, 0])
        right = fig.add_subplot(grid[r, 1], projection="3d")
        overlay = rgb.astype(float) / 255
        clouds = []
        for j, (det, mask, xyz) in enumerate(instances):
            color = palette[j % len(palette)]
            overlay[mask] = overlay[mask] * 0.55 + color * 0.45
            x1, y1, x2, y2 = det["bbox_xyxy"]
            left.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, linewidth=1.2))
            left.text(
                x1,
                max(14, y1),
                f"{det['object_id']}  {det['score']:.2f}",
                fontsize=8,
                color="white",
                bbox=dict(facecolor=color * 0.6, edgecolor="none", pad=1.5),
            )
            if len(xyz):
                clouds.append(xyz)
                right.scatter(*xyz.T, c=[color], s=0.8, alpha=0.85, depthshade=True, rasterized=True)
        left.imshow(overlay)
        left.set_title(f"Frame {idx:06}   |   {len(instances)} instances   |   {sum(map(len,clouds)):,} filtered points", fontsize=10)
        left.axis("off")
        if clouds:
            xyz = np.concatenate(clouds)
            right.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 0.01))
        right.view_init(elev=-48, azim=-78)
        right.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        for axis in (right.xaxis, right.yaxis, right.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        right.tick_params(labelsize=7, pad=0)
    fig.savefig(assets / "predicted_rgbd.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "reports", "assets", "manifest"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    source = ROOT / "datasets/raw/tless_phase1/test_primesense/000014"
    output = a.build / "predicted-clouds"
    cfg = yaml.safe_load((ROOT / "config/pipeline_config.yaml").read_text(encoding="utf8"))
    with TemporaryDirectory(dir=a.build, prefix="unlabelled-") as raw:
        scene = Path(raw) / "test_primesense/000014"
        scene.mkdir(parents=True)
        for name in ("rgb", "depth"):
            shutil.copytree(source / name, scene / name)
        shutil.copy2(source / "scene_camera.json", scene)
        subprocess.run(
            [
                a.build / "run_vision_pipeline.exe",
                "--backend",
                "cuda-fp16",
                "--model-manifest",
                a.manifest,
                "--dataset",
                raw,
                "--config",
                ROOT / "config",
                "--output",
                output,
            ],
            check=True,
        )
        inputs = sorted((scene / "rgb").glob("*.png"))
        listing, rows = Path(raw) / "inputs.txt", Path(raw) / "reference.jsonl"
        listing.write_text("\n".join(str(v.resolve()) for v in inputs) + "\n", encoding="utf8")
        dump = Path(raw) / "capture"
        subprocess.run(
            [a.build / "run_seg_benchmark.exe", a.manifest, "cuda-fp16", listing, rows, "0", "--dump", dump],
            check=True,
        )
        standalone = {}
        for i, row in enumerate(map(json.loads, rows.read_text().splitlines())):
            standalone[int(inputs[i].stem)] = [
                (det, (dump / f"{i}_{j}.mask").read_bytes()) for j, det in enumerate(row["instances"])
            ]
    report = read_json(output / "summary.json")
    save_json(a.reports / "cloud-replay.json", report)
    frames, checks = [], []
    for fr in report["frames"]:
        if fr["mask_source"] != "prediction" or fr["fp32_reviewed"]:
            raise ValueError("Unexpected mask source or precision in the pure FP16 replay")
        idx = fr["frame_id"]
        name = f"{idx:06}"
        folder = output / report["cloud_directory"] / name
        rgb = image(source / "rgb" / (name + ".png"))
        z = filtered_depth(
            image(source / "depth" / (name + ".png")),
            fr["meters_per_tick"],
            image(folder / "flying.pgm") > 0,
            cfg["depth"],
        )
        current = []
        if len(fr["instances"]) != len(standalone[idx]):
            raise ValueError("Different prediction count through the RGB-D entry point")
        for det in fr["instances"]:
            j, obj = det["prediction_index"], det["object_id"]
            stem = f"prediction_{j:06}_obj_{obj:06}"
            mask = image(folder / (stem + ".pgm")) > 0
            other, raw_mask = standalone[idx][j]
            if (
                mask.tobytes() != raw_mask
                or other["object_id"] != obj
                or abs(other["score"] - det["score"]) > 1e-8
                or not np.allclose(other["box"], det["bbox_xyxy"], atol=1e-6, rtol=0)
            ):
                raise ValueError("RGB-only prediction differs from the registered RGB-D prediction")
            eroded = eroded_mask(mask, cfg["erosion_radius"])
            projected, inside, voxels = reference_voxels(eroded, z, fr["K"], cfg)
            counts = det["counts"]
            if (int(mask.sum()), int(eroded.sum()), projected, inside, len(voxels)) != (
                det["mask_pixels"],
                det["eroded_pixels"],
                counts["projected"],
                counts["workspace"],
                counts["voxels"],
            ):
                raise ValueError(f"Mask, depth or voxel membership differs at {name}/{stem}")
            cloud = read_cloud(folder / (stem + ".ply"))
            normal_error = shape_and_normals(cloud, counts)
            xyz = cloud["xyz"].astype(float)
            distance = float(cKDTree(voxels).query(xyz)[0].max()) if len(xyz) else None
            if distance is not None and distance > 2e-7:
                raise ValueError("Output point is not a centroid of a predicted-mask voxel")
            checks.append(
                dict(
                    frame=idx,
                    index=j,
                    object=obj,
                    projected=projected,
                    points=len(xyz),
                    mask_pixels=int(mask.sum()),
                    max_voxel_error_m=distance,
                    max_normal_error=normal_error,
                )
            )
            current.append((det, mask, xyz))
        frames.append((idx, rgb, current))
    if len(frames) != 3 or not any(row["points"] for row in checks):
        raise RuntimeError("Incomplete real RGB-D verification")
    save_json(
        a.reports / "cloud-verification.json",
        dict(
            input_files=["scene_camera.json", "rgb/*.png", "depth/*.png"],
            frame_ids=[v[0] for v in frames],
            standalone_masks_bit_exact=True,
            instances=checks,
            point_count=sum(r["points"] for r in checks),
        ),
    )
    render_cloud(frames, a.assets)
    print(
        f"Checked {len(frames)} frames, {len(checks)} predicted masks, {sum(r['points'] for r in checks)} points."
    )


if __name__ == "__main__":
    main()
