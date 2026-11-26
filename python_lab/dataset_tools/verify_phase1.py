"""Verify the C++ output against the original T-LESS PNGs, meshes and BOP metadata."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from phase1_cloud import read_cloud

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def image(path):
    with Image.open(path) as im:
        return np.array(im)


def reference_projection(depth, rgb, camera, bounds):
    # Match the storage precision of the SDK's metric depth image, then invert K in float64.
    z = (depth.astype(np.float64) * (camera["depth_scale"] * 0.001)).astype(np.float32).astype(np.float64)
    rows, cols = np.indices(depth.shape)
    fx, skew, cx, _, fy, cy, *_ = camera["cam_K"]
    yn = (rows - cy) / fy
    xyz = np.stack((z * ((cols - cx - skew * yn) / fx), z * yn, z), axis=-1)
    inside = (z > 0) & np.all((xyz >= bounds["min"]) & (xyz <= bounds["max"]), axis=-1)
    return xyz[inside].astype(np.float32), rgb[inside], z


def shape_and_normals(cloud, counts):
    steps = [counts[key] for key in ("projected", "workspace", "voxels", "off_plane", "supported", "normals")]
    require(all(a >= b for a, b in zip(steps, steps[1:])) and steps[-1] == len(cloud), "Cloud stage counts")
    if not len(cloud):
        return 0.0
    normals = cloud["normal"].astype(np.float64)
    points = cloud["xyz"].astype(np.float64)
    require(np.isfinite(points).all() and np.isfinite(normals).all(), "Non-finite PLY geometry")
    error = float(np.max(np.abs(np.linalg.norm(normals, axis=1) - 1)))
    require(error < 2e-6 and np.all(np.einsum("ij,ij->i", normals, -points) >= -2e-7), "Normal length or sign")
    return error


def eroded_mask(mask, radius):
    if not radius:
        return mask
    padded = np.pad(mask, radius, constant_values=False)
    return np.lib.stride_tricks.sliding_window_view(padded, (2 * radius + 1,) * 2).all(axis=(-1, -2))


def verify_models(dataset, models, model_yaml, manifest):
    info = load(dataset / "models_cad/models_info.json")
    require(sorted(m["id"] for m in models) == manifest["objects"], "Object selection")
    largest = 0.0
    for model in models:
        i = model["id"]
        meta, official = model_yaml[i], info[str(i)]
        expected = "continuous_symmetric" if "symmetries_continuous" in official else (
            "discrete_symmetric" if "symmetries_discrete" in official else "asymmetric")
        require(model["symmetry"] == meta["symmetry"] == expected, "Symmetry class")
        if expected == "discrete_symmetric":
            transforms = np.array(official["symmetries_discrete"]).reshape(-1, 4, 4)
            transforms[:, :3, 3] *= 0.001
            np.testing.assert_allclose(np.reshape(meta["transforms"], (-1, 4, 4)), transforms, atol=1e-9)
        elif expected == "continuous_symmetric":
            motion, = official["symmetries_continuous"]
            np.testing.assert_allclose(meta["axis"], motion["axis"])
            np.testing.assert_allclose(meta["offset_m"], np.array(motion["offset"]) * 0.001)
        np.testing.assert_allclose(model["diameter_m"], official["diameter"] * 0.001)
        with (dataset / meta["cad"]).open(encoding="ascii") as file:
            header = []
            for line in file:
                if line.strip() == "end_header":
                    break
                header.append(line.strip())
            nv, = [int(s.split()[-1]) for s in header if s.startswith("element vertex")]
            nf, = [int(s.split()[-1]) for s in header if s.startswith("element face")]
            require((nv, nf) == (model["vertices"], model["triangles"]), "CAD vertex / triangle count")
            v = np.loadtxt(file, max_rows=nv, usecols=(0, 1, 2)) * meta["model_scale_to_m"]
        for stem, actual in (("min", v.min(axis=0)), ("size", np.ptp(v, axis=0))):
            declared = np.array(meta[f"bounds_{stem}_m"])
            np.testing.assert_allclose(declared, [official[f"{stem}_{a}"] * 0.001 for a in "xyz"], atol=1e-12)
            diff = float(np.max(abs(actual - declared)))
            largest = max(largest, diff)
            require(diff <= 1e-6, f"CAD bounds on object {i}")
    return largest


def verify_view(frame, camera, gt, info, scene, run, cfg):
    ident = frame["frame_id"]
    name = f"{ident:06d}"
    depth_path = scene / "depth" / (name + ".png")
    header = depth_path.read_bytes()[:26]
    require(header[24:26] == bytes([16, 0]), "Source must be gray16 PNG")
    depth, rgb = image(depth_path), image(scene / "rgb" / (name + ".png"))
    require(depth.shape == (frame["height"], frame["width"]) and not frame["has_capture_time"], "Image metadata")
    np.testing.assert_allclose(frame["K"], camera["cam_K"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(frame["meters_per_tick"], camera["depth_scale"] * 0.001)
    expected, colors, z = reference_projection(depth, rgb, camera, cfg["workspace"])
    raw = read_cloud(run / name / "raw.ply")
    require(len(raw) == len(expected) == frame["raw_workspace"], "Workspace projection length")
    np.testing.assert_array_equal(raw["rgb"], colors)
    difference = float(np.max(np.abs(expected - raw["xyz"])))
    require(difference < 1e-7, "Raw optical coordinates")
    valid = (z >= cfg["depth"]["min_m"]) & (z <= cfg["depth"]["max_m"])
    require(np.count_nonzero(~valid) == frame["invalid"], "Invalid-depth count")
    flying = image(run / name / "flying.pgm") > 0
    require(flying.shape == z.shape and int(flying.sum()) == frame["flying"] and not np.any(flying & ~valid), "Flying-pixel map")
    require(int(np.count_nonzero(valid & ~flying)) == frame["counts"]["projected"], "Filtered pixel count")
    clean = read_cloud(run / name / "clean.ply")
    norm_error = shape_and_normals(clean, frame["counts"])
    plane, counts = frame["plane"], frame["counts"]
    require(counts["voxels"] - counts["off_plane"] == plane["inliers"], "Removed supporting-plane points")
    angle = distance = None
    if plane["detected"]:
        n = np.array(plane["normal"])
        world_up = np.array(camera["cam_R_w2c"]).reshape(3, 3)[:, 2]
        angle = float(np.degrees(np.arccos(np.clip(np.dot(n, world_up) / np.linalg.norm(world_up), -1, 1))))
        distance = float(abs(n @ (np.array(camera["cam_t_w2c"]) * 0.001) + plane["offset_m"]) * 1000)
        require(angle < 3 and distance < 3, "Fitted support disagrees with the reference world plane")
        require(plane["inliers"] >= counts["voxels"] * cfg["plane"]["min_fraction"], "Plane support fraction")
        require(plane["rms_m"] <= cfg["plane"]["threshold_m"], "Plane RMS")
        d = np.abs(clean["xyz"].astype(np.float64) @ n + plane["offset_m"])
        require(np.all(d > cfg["plane"]["threshold_m"] - 1e-7), "Inlier left in clean PLY")
    else:
        require(plane["normal"] is None and plane["rms_m"] is None and plane["inliers"] == 0, "Absent support output")
    require(plane["detected"] == (ident != 493), "Expected high- and low-elevation decisions in this pinned subset")
    require(len(gt) == len(info) == len(frame["instances"]), "GT occurrence count")
    empty = []
    for j, (instance, truth, visibility) in enumerate(zip(frame["instances"], gt, info)):
        obj = truth["obj_id"]
        require((instance["gt_index"], instance["object_id"]) == (j, obj), "GT/mask indexing")
        np.testing.assert_allclose(instance["gt_t_m2c_m"], np.array(truth["cam_t_m2c"]) * 0.001, atol=1e-10)
        np.testing.assert_allclose(instance["gt_R_m2c"], truth["cam_R_m2c"], atol=1e-10)
        np.testing.assert_allclose(instance["visible_fraction"], visibility["visib_fract"], atol=1e-10)
        mask = image(scene / "mask_visib" / f"{name}_{j:06d}.png") > 0
        eroded = eroded_mask(mask, cfg["erosion_radius"])
        require(int(mask.sum()) == instance["mask_pixels"] == visibility["px_count_visib"], "Visible pixels")
        require(int(eroded.sum()) == instance["eroded_pixels"], "Mask erosion boundaries")
        require(np.count_nonzero(eroded & valid & ~flying) == instance["counts"]["projected"], "Instance depth sample count")
        local = read_cloud(run / name / f"instance_{j:06d}_obj_{obj:06d}.ply")
        norm_error = max(norm_error, shape_and_normals(local, instance["counts"]))
        if len(local):
            require(instance["status"] == "ok", "Nonempty instance status")
        else:
            require(instance["status"] != "ok", "Empty instance status")
            nonzero = z[mask & (z > 0)]
            empty.append(dict(gt_index=j, object_id=obj, status=instance["status"], mask_pixels=int(mask.sum()),
                              measured_depth_pixels=len(nonzero), min_measured_depth_m=float(nonzero.min()) if len(nonzero) else None))
    return dict(frame=ident, elevation_deg=camera["elev"], checked_raw_points=len(raw), checked_clean_points=len(clean),
                max_projection_difference_m=difference, exact_rgb=True, max_normal_length_error=norm_error,
                plane_angle_to_world_up_deg=angle, distance_to_world_origin_mm=distance, instances=len(gt), empty=empty)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "datasets/raw/tless_phase1")
    p.add_argument("--replay", type=Path, default=ROOT / "datasets/generated/phase1")
    p.add_argument("--report", type=Path, default=ROOT / "reports/phase1/verification.json")
    args = p.parse_args()
    manifest = load(ROOT / "datasets/phase1_manifest.json")
    for name, digest in manifest["files"].items():
        require(hashlib.sha256((args.dataset / name).read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {name}")
    replay = load(args.replay / "summary.json")
    require(replay["coordinate_frame"] == "camera_optical_frame" and replay["length_unit"] == "m", "Output units")
    cfg = yaml.safe_load((ROOT / "config/pipeline_config.yaml").read_text(encoding="utf-8"))
    catalog = yaml.safe_load((ROOT / "config/objects_meta.yaml").read_text(encoding="utf-8"))
    require([f["frame_id"] for f in replay["frames"]] == manifest["views"], "Replay frame order")
    aabb = verify_models(args.dataset, replay["models"], catalog["objects"], manifest)
    scene = args.dataset / manifest["scene"]
    cameras, gt, info = [load(scene / (s + ".json")) for s in ("scene_camera", "scene_gt", "scene_gt_info")]
    results = []
    for frame in replay["frames"]:
        key = str(frame["frame_id"])
        results.append(verify_view(frame, cameras[key], gt[key], info[key], scene, args.replay / replay["cloud_directory"], cfg))
    report = dict(verified=True, sha256_files=len(manifest["files"]), models=len(replay["models"]),
                  max_cad_aabb_error_m=aabb, frames=results)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(results)} real frames, {sum(r['instances'] for r in results)} instance masks, "
          f"{sum(r['checked_raw_points'] for r in results):,} raw point coordinates and RGB values.")


if __name__ == "__main__":
    main()
