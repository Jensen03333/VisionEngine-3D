"""Run the native calibration CLI on paired sensor recordings and independently generated SE(3) trials."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]


def dump(path, data, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=None if compact else 2, allow_nan=False) + "\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_reference(path, relative_to):
    """Use portable relative references, or an absolute path across Windows volumes."""
    if path.anchor.casefold() != relative_to.anchor.casefold():
        return path.as_posix()
    return Path(os.path.relpath(path, relative_to)).as_posix()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def run(engine, *args):
    p = subprocess.run(
        [str(engine), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if p.stdout.strip():
        print(p.stdout.rstrip(), flush=True)
    if p.returncode:
        raise RuntimeError(f"Native calibration exited with code {p.returncode}")


def rigid(rotation, translation):
    p = np.eye(4)
    p[:3, :3] = rotation
    p[:3, 3] = translation
    return p


def inverse(p):
    return rigid(p[:3, :3].T, -p[:3, :3].T @ p[:3, 3])


def delta(a, b):
    rot = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000), float(np.degrees(rot))


def orthogonal(raw):
    p = np.array(raw, dtype=float).reshape(4, 4)
    np.testing.assert_allclose(p[3], [0, 0, 0, 1], atol=1e-8)
    r = p[:3, :3]
    check(np.linalg.norm(r.T @ r - np.eye(3)) < 1e-5 and np.linalg.det(r) > 0, "Invalid recorded rotation")
    u, _, vt = np.linalg.svd(r)
    return rigid(u @ vt, p[:3, 3])


def native_pose(raw):
    m = np.asarray(raw).reshape(4, 4)
    np.testing.assert_allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-10)
    check(abs(np.linalg.det(m[:3, :3]) - 1) < 1e-9, "Improper native rotation")
    return m


def brown(xy, k, distortion):
    x, y = xy.T
    k1, k2, p1, p2, k3 = distortion
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.column_stack(
        (
            k[0, 0] * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + k[0, 2],
            k[1, 1] * (y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + k[1, 2],
        )
    )


def project(target, obj, k, distortion):
    camera = obj @ target[:3, :3].T + target[:3, 3]
    return brown(camera[:, :2] / camera[:, 2, None], k, distortion)


def heldout_corners(obj, obs, k, d, cols):
    # Only parity-even observations initialize and optimize this PnP. Odd corners are scored afterward.
    index = np.arange(len(obj))
    used = ((index // cols + index % cols) % 2) == 0
    xy = (obs[used] - k[:2, 2]) / [k[0, 0], k[1, 1]]
    board = np.column_stack((obj[used, :2], np.ones(used.sum())))
    linear = np.zeros((2 * len(board), 9))
    linear[::2, :3] = linear[1::2, 3:6] = board
    linear[::2, 6:] = -xy[:, 0:1] * board
    linear[1::2, 6:] = -xy[:, 1:2] * board
    h = np.linalg.svd(linear, full_matrices=False)[2][-1].reshape(3, 3)
    h *= np.sign(h[2, 2]) * 2 / (np.linalg.norm(h[:, 0]) + np.linalg.norm(h[:, 1]))
    u, _, vt = np.linalg.svd(np.column_stack((h[:, 0], h[:, 1], np.cross(h[:, 0], h[:, 1]))))
    initial = np.r_[Rotation.from_matrix(u @ vt).as_rotvec(), h[:, 2]]

    def predict(params, mask):
        return project(rigid(Rotation.from_rotvec(params[:3]).as_matrix(), params[3:]), obj[mask], k, d)

    fit = least_squares(lambda p: (predict(p, used) - obs[used]).ravel(), initial, method="lm", max_nfev=180)
    check(fit.success, "Independent PnP failed")
    return np.linalg.norm(predict(fit.x, ~used) - obs[~used], axis=1)


def verify_camera(camera):
    k = np.reshape(camera["K"], (3, 3))
    d = camera["distortion"]
    obj = np.array(
        [
            (c * camera["square_m"], r * camera["square_m"], 0)
            for r in range(camera["rows"])
            for c in range(camera["columns"])
        ]
    )
    errors, disjoint = {"fit": [], "holdout": []}, []
    max_discrepancy = 0
    for v in camera["views"]:
        p, obs = native_pose(v["T_cam_target"]), np.array(v["observed_px"])
        projection = project(p, obj, k, d)
        max_discrepancy = max(max_discrepancy, float(np.max(abs(projection - np.array(v["projected_px"])))))
        residual = np.linalg.norm(projection - obs, axis=1)
        np.testing.assert_allclose(residual.mean(), v["mean_px"], atol=1.2e-5)
        errors[v["role"]].extend(residual)
        if v["role"] == "holdout":
            disjoint.extend(heldout_corners(obj, obs, k, d, camera["columns"]))
    check(max_discrepancy < 0.0001, "Independent projection differs from native model")
    samples = np.asarray(camera["map_samples"])
    xy = (samples[:, :2] - k[:2, 2]) / [k[0, 0], k[1, 1]]
    map_error = float(np.max(abs(brown(xy, k, d) - samples[:, 2:])))
    check(map_error < 0.0001, "Undistortion map samples disagree")
    result = {
        "fit_views": camera["fit_views"],
        "holdout_views": camera["holdout_views"],
        "missing": camera["missing"],
        "corners_per_frame": len(obj),
        "max_projection_disagreement_px": max_discrepancy,
        "max_map_disagreement_px": map_error,
    }
    for role, e in [*errors.items(), ("disjoint_holdout", disjoint)]:
        a = np.array(e)
        result[role] = {
            "n_corners": len(a),
            "mean_px": float(a.mean()),
            "rms_px": float(np.sqrt(np.mean(a * a))),
            "p95_px": float(np.percentile(a, 95)),
            "max_px": float(a.max()),
        }
        check(result[role]["mean_px"] < 0.3 and result[role]["rms_px"] < 0.3, f"{role} pixel target missed")
    return result


def capture(i, role, g, c):
    return {"id": str(i), "role": role, "T_base_tcp": g.ravel().tolist(), "T_cam_target": c.ravel().tolist()}


def session(name, mount, rows):
    return dict(name=name, mount=mount, length_unit="m", samples=rows)


def pack_rows(source, j):
    return np.asarray(source[j]).reshape(4, 4)


def real_sources(root, cam, ids, held):
    robot = np.loadtxt(root / "robot_cali.txt", skiprows=1).reshape(-1, 4, 4)
    check(
        len(robot) == int((root / "robot_cali.txt").read_text().split()[0]) == len(ids), "Robot frame count"
    )
    with (root / "reference_camera.txt").open() as f:
        check(int(f.readline()) == len(ids), "Reference camera count")
        known = {}
        for row in f:
            vals = row.split()
            a = np.asarray(vals[10:22], dtype=float)
            known[Path(vals[0]).stem] = orthogonal(rigid(a[:9].reshape(3, 3), a[9:12] * 0.001))
    seen = {int(v["id"]): v for v in cam["views"]}
    raw, published = [], []
    for i in ids:
        # The authors store base in gripper and translations in millimetres.
        gripper_from_base = robot[i].copy()
        gripper_from_base[:3, 3] *= 0.001
        g = inverse(orthogonal(gripper_from_base))
        role = "holdout" if i in held else "fit"
        raw.append(
            {
                **capture(i, role, g, native_pose(seen[i]["T_cam_target"])),
                "observed_px": seen[i]["observed_px"],
            }
        )
        published.append(capture(i, role, g, known[f"image{i}"]))
    camera_keys = ("width", "height", "columns", "rows", "square_m", "K", "distortion")
    return [
        {**session("ds1_images", "eye_in_hand", raw), "checkerboard": {k: cam[k] for k in camera_keys}},
        session("ds1_published", "eye_in_hand", published),
    ]


def verify_real(native, source_sessions, root):
    checks = {}
    reference = (root / "reference_axzb.txt").read_text().split("Z 0")[1]
    z = np.array(reference.split(), dtype=float).reshape(4, 4)
    z[:3, 3] *= 0.001
    author_x = inverse(orthogonal(z))
    for ex, data in zip(native["sessions"], source_sessions):
        check(ex["name"] == data["name"], "Native/source session mismatch")
        m = {}
        for method, value in ex["methods"].items():
            x = native_pose(value["T_tcp_cam"])
            rows = data["samples"]
            base = [pack_rows(r, "T_base_tcp") @ x @ pack_rows(r, "T_cam_target") for r in rows]
            train = [p for p, r in zip(base, rows) if r["role"] == "fit"]
            qs = Rotation.from_matrix([p[:3, :3] for p in train]).as_quat()
            _, axes = np.linalg.eigh(qs.T @ qs)
            anchor = rigid(
                Rotation.from_quat(axes[:, -1]).as_matrix(), np.mean([p[:3, 3] for p in train], axis=0)
            )
            np.testing.assert_allclose(anchor, native_pose(value["T_base_target_anchor"]), atol=1e-9)
            local = {"fit": [], "holdout": []}
            for p, r, n in zip(base, rows, value["samples"]):
                check(n["id"] == r["id"], "Robot and image pose ID mismatch")
                np.testing.assert_allclose(p, native_pose(n["T_base_target"]), atol=1e-9)
                mm, deg = delta(p, anchor)
                np.testing.assert_allclose([mm, deg], [n["translation_mm"], n["rotation_deg"]], atol=2e-7)
                local[r["role"]].append([mm, deg])
            rr = {}
            for role, residuals in local.items():
                rms = np.sqrt(np.mean(np.square(residuals), axis=0))
                np.testing.assert_allclose(
                    rms, [value[role]["translation_rms_mm"], value[role]["rotation_rms_deg"]], atol=1e-8
                )
                rr[role] = dict(
                    n=len(residuals), translation_rms_mm=float(rms[0]), rotation_rms_deg=float(rms[1])
                )
            rr["difference_to_author_estimate_mm_deg"] = list(delta(x, author_x))
            rr["excitation_ratio"] = value["excitation_ratio"]
            if "refined" in value:
                ref = value["refined"]
                x_ref, y_ref = native_pose(ref["T_tcp_cam"]), native_pose(ref["anchor"])
                cb = data["checkerboard"]
                obj = np.array(
                    [
                        (c * cb["square_m"], r * cb["square_m"], 0)
                        for r in range(cb["rows"])
                        for c in range(cb["columns"])
                    ]
                )
                rms_by_role = {}
                for role in ("fit", "holdout"):
                    distances = []
                    pose_closure = []
                    for row in (r for r in rows if r["role"] == role):
                        g = pack_rows(row, "T_base_tcp")
                        prediction = inverse(x_ref) @ inverse(g) @ y_ref
                        residual = (
                            project(prediction, obj, np.reshape(cb["K"], (3, 3)), cb["distortion"])
                            - row["observed_px"]
                        )
                        distances.extend(np.sum(residual**2, axis=1))
                        pose_closure.append(delta(g @ x_ref @ pack_rows(row, "T_cam_target"), y_ref))
                    rms = float(np.sqrt(np.mean(distances)))
                    np.testing.assert_allclose(rms, ref[role + "_robot_rms_px"], atol=2e-5)
                    rms_by_role[role] = {
                        "robot_rms_px": rms,
                        "pose_closure_rms_mm_deg": np.sqrt(np.mean(np.square(pose_closure), axis=0)).tolist(),
                    }
                check(
                    ref["fit_robot_rms_px"] <= ref["initial_robot_rms_px"],
                    "Pixel refinement increased its objective",
                )
                rr["refined"] = {
                    **rms_by_role,
                    "initial_robot_rms_px": ref["initial_robot_rms_px"],
                    "difference_to_author_estimate_mm_deg": list(delta(x_ref, author_x)),
                }
            m[method] = rr
        x1, x2 = (native_pose(v["T_tcp_cam"]) for v in ex["methods"].values())
        checks[ex["name"]] = {"methods": m, "method_difference_mm_deg": list(delta(x1, x2))}
        if "checkerboard" in data:
            a, b = (native_pose(v["refined"]["T_tcp_cam"]) for v in ex["methods"].values())
            checks[ex["name"]]["refined_method_difference_mm_deg"] = list(delta(a, b))
    return checks


def perturbed(p, rng, translation_mm, rotation_deg):
    r = Rotation.from_rotvec(rng.normal(0, np.deg2rad(rotation_deg), 3)).as_matrix()
    return rigid(p[:3, :3] @ r, p[:3, 3] + rng.normal(0, translation_mm / 1000, 3))


def generated(mount, n, cone, level, seed):
    # Nested design: identical ideal trajectory/noise draws for each sample count or noise level.
    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(51000 + seed)
    if mount == "eye_in_hand":
        x = rigid(Rotation.from_rotvec([0.45, -0.21, 0.32]).as_matrix(), [0.066, -0.045, 0.118])
        fixed = rigid(Rotation.from_euler("xyz", [np.pi - 0.12, 0.16, 0.2]).as_matrix(), [0.45, 0, 0.12])
    else:
        x = rigid(Rotation.from_euler("xyz", [np.pi - 0.28, 0.21, 0.35]).as_matrix(), [0.47, -0.03, 0.92])
        fixed = rigid(Rotation.from_rotvec([0.15, -0.37, 0.22]).as_matrix(), [0.035, 0.011, 0.13])
    st, sr = {"exact": (0, 0), "nominal": (0.05, 0.01), "stress": (0.35, 0.08)}[level]
    rows = []
    for i in range(n):
        # Uniform solid angle on a cone. Angles are signed and independent of axis opening.
        z = rng.uniform(np.cos(np.deg2rad(cone)), 1)
        a = rng.uniform(-np.pi, np.pi)
        axis = np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z])
        rotation = Rotation.from_rotvec(
            axis * np.deg2rad(rng.uniform(20, 65)) * rng.choice([-1, 1])
        ).as_matrix()
        rotation = np.diag([1.0, -1.0, -1.0]) @ rotation
        rotation_ct = (
            (rotation @ x[:3, :3]).T @ fixed[:3, :3]
            if mount == "eye_in_hand"
            else x[:3, :3].T @ rotation @ fixed[:3, :3]
        )
        center = np.array([0.0, 0.0, 0.73]) + rng.uniform([-0.065, -0.05, -0.075], [0.065, 0.05, 0.075])
        sight = center - rotation_ct @ np.array([0.09975, 0.07125, 0.0])
        if mount == "eye_in_hand":
            position = fixed[:3, 3] - rotation @ (x[:3, :3] @ sight + x[:3, 3])
        else:
            position = x[:3, 3] + x[:3, :3] @ sight - rotation @ fixed[:3, 3]
        g = rigid(rotation, position)
        c = inverse(x) @ (inverse(g) if mount == "eye_in_hand" else g) @ fixed
        corners = (
            np.array([[0, 0, 0], [0.1995, 0, 0], [0, 0.1425, 0], [0.1995, 0.1425, 0]]) @ c[:3, :3].T
            + c[:3, 3]
        )
        uv = corners[:, :2] / corners[:, 2, None] * 600 + [320, 240]
        check(
            np.all(corners[:, 2] > 0) and np.all((uv >= 0) & (uv < [640, 480])),
            "Synthetic board outside its camera",
        )
        rows.append(capture(i, "fit", perturbed(g, noise_rng, st, sr), perturbed(c, noise_rng, st, sr)))
    name = f"{mount}_{n}_{cone}_{level}_{seed}"
    return session(name, mount, rows), x, st, sr


def noise_study(engine, work, reports):
    sessions, truth, descriptors = [], {}, {}
    for mount in ("eye_in_hand", "eye_to_hand"):
        for n in (8, 16, 32):
            for cone in (6, 70):
                for level in ("exact", "nominal", "stress"):
                    for seed in range(1701, 1707):
                        s, x, st, sr = generated(mount, n, cone, level, seed)
                        sessions.append(s)
                        truth[s["name"]] = x
                        descriptors[s["name"]] = dict(
                            mount=mount,
                            n=n,
                            cone_deg=cone,
                            level=level,
                            seed=seed,
                            input_sigma_mm=st,
                            input_sigma_deg=sr,
                        )
    inp, output = work / "noise-input.json", work / "noise-native.json"
    dump(inp, {"sessions": sessions}, compact=True)
    run(engine, "handeye", inp, output, "--summary")
    rows = []
    for s in load(output)["sessions"]:
        for method, val in s["methods"].items():
            desc = descriptors[s["name"]]
            key = "T_tcp_cam" if desc["mount"] == "eye_in_hand" else "T_base_cam"
            mm, deg = delta(native_pose(val[key]), truth[s["name"]])
            rows.append(
                {
                    **desc,
                    "method": method,
                    "translation_mm": mm,
                    "rotation_deg": deg,
                    "excitation_ratio": val["excitation_ratio"],
                }
            )
    check(len(rows) == 2 * len(sessions), "Missing trial")
    with (reports / "noise_trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    exact = [r for r in rows if r["level"] == "exact"]
    check(
        max(r["translation_mm"] for r in exact) < 1e-5 and max(r["rotation_deg"] for r in exact) < 1e-5,
        "Noiseless recovery failed",
    )
    # Declared operating point: >=16 widely dispersed physical stops, nominal per-axis sensor noise.
    acceptance = [r for r in rows if r["level"] == "nominal" and r["n"] >= 16 and r["cone_deg"] == 70]
    check(
        len(acceptance) == 48 and max(r["translation_mm"] for r in acceptance) < 0.5,
        "0.5 mm known-truth operating point failed",
    )
    by_group = []
    keys = ("mount", "n", "cone_deg", "level", "method")
    for group in sorted({tuple(r[k] for k in keys) for r in rows}):
        a = np.array(
            [[r["translation_mm"], r["rotation_deg"]] for r in rows if tuple(r[k] for k in keys) == group]
        )
        by_group.append(
            {
                **dict(zip(keys, group)),
                "runs": len(a),
                "median_mm_deg": np.median(a, axis=0).tolist(),
                "max_mm_deg": a.max(axis=0).tolist(),
                "below_half_mm": int((a[:, 0] < 0.5).sum()),
            }
        )
    return {
        "synthetic": True,
        "trials": len(rows),
        "seeds": list(range(1701, 1707)),
        "nominal_acceptance_runs": len(acceptance),
        "nominal_max_mm": max(r["translation_mm"] for r in acceptance),
        "nominal_max_deg": max(r["rotation_deg"] for r in acceptance),
        "all_conditions_max_mm": max(r["translation_mm"] for r in rows),
        "grouped": by_group,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--dataset", type=Path, default=ROOT / "datasets/raw/phase2_ds1")
    p.add_argument("--work", type=Path, default=ROOT / "datasets/generated/phase2")
    p.add_argument("--reports", type=Path, default=ROOT / "reports/phase2")
    p.add_argument("--config", type=Path, required=True, help="Write a DS1-specific example YAML")
    args = p.parse_args()
    work, reports = args.work.resolve(), args.reports.resolve()
    work.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    spec = load(ROOT / "datasets/phase2_manifest.json")
    raw = args.dataset.resolve()
    for item, h in spec["files"].items():
        check(hashlib.sha256((raw / item).read_bytes()).hexdigest() == h, f"Checksum mismatch: {item}")
    board_values = (raw / "calibration_object.txt").read_text().split()
    dim = dict(zip(board_values[::2], map(float, board_values[1::2])))
    check(dim["chess_mm_height"] == dim["chess_mm_width"], "Expected square cells")
    board = {
        "columns": int(dim["chess_width"]),
        "rows": int(dim["chess_height"]),
        "square_m": dim["chess_mm_width"] * 0.001,
    }
    ids = spec["image_ids"]
    held = set(spec["holdout_ids"])
    views = [
        dict(
            id=str(i),
            role="holdout" if i in held else "fit",
            path=file_reference(raw / f"images/camera0/image{i}.png", work),
        )
        for i in ids
    ]
    dump(work / "camera-input.json", dict(board=board, positive_board_x="image_up", views=views))
    engine = args.engine.resolve()
    run(engine, "camera", work / "camera-input.json", work / "camera")
    cam = load(work / "camera/camera.json")
    check(
        cam["fit_views"] == len(ids) - len(held) and cam["holdout_views"] == len(held) and not cam["missing"],
        "Missing DS1 detections",
    )
    check({int(v["id"]) for v in cam["views"] if v["role"] == "holdout"} == held, "Holdout mismatch")
    quality = verify_camera(cam)
    archived_camera = dict(cam)
    for key in ("preview_observed", "preview_undistorted"):
        archived_camera[key] = file_reference(work / "camera" / cam[key], reports)
    dump(reports / "camera.json", archived_camera)
    real = real_sources(raw, cam, ids, held)
    dump(work / "robot-input.json", {"sessions": real}, compact=True)
    run(engine, "handeye", work / "robot-input.json", reports / "handeye.json")
    fitted = load(reports / "handeye.json")
    physical = verify_real(fitted, real, raw)
    tsai = fitted["sessions"][0]["methods"]["tsai_lenz"]["refined"]
    cfg = {
        "schema": 1,
        "dataset": "USDA Tabb DS1, Sony XCD / Denso VS-6577GM-B",
        "camera": {
            "K": cam["K"],
            "distortion": cam["distortion"],
            "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
            "width": cam["width"],
            "height": cam["height"],
            "frame": "camera_optical_frame",
        },
        "hand_eye": {
            "mount": "eye_in_hand",
            "length_unit": "m",
            "method": "tsai_lenz_then_pixel_refinement",
            "T_tcp_cam": tsai["T_tcp_cam"],
            "frame_convention": "T_a_b maps b into a",
            "tcp_frame": "recorded robot flange",
            "fit_ids": [i for i in ids if i not in held],
        },
    }
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    sample = next(r for r in real[0]["samples"] if r["role"] == "holdout")
    request = dict(length_unit="m", T_base_tcp=sample["T_base_tcp"], T_cam_obj=sample["T_cam_target"])
    dump(work / "object.json", request)
    run(engine, "transform", args.config, work / "object.json", reports / "base_object.json")
    transformed = load(reports / "base_object.json")
    truth = (
        pack_rows(sample, "T_base_tcp") @ native_pose(tsai["T_tcp_cam"]) @ pack_rows(sample, "T_cam_target")
    )
    np.testing.assert_allclose(native_pose(transformed["T_base_obj"]), truth, atol=1e-9)
    # A fixed rig maps the optical axes without a tool-pose field.
    bench = rigid(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float), [0.45, -0.12, 0.35])
    dump(
        work / "fixed-rig.json",
        {"hand_eye": {"mount": "eye_to_hand", "length_unit": "m", "T_base_cam": bench.ravel().tolist()}},
    )
    dump(work / "fixed-object.json", {"length_unit": "m", "T_cam_obj": sample["T_cam_target"]})
    run(engine, "transform", work / "fixed-rig.json", work / "fixed-object.json", work / "fixed-result.json")
    np.testing.assert_allclose(
        native_pose(load(work / "fixed-result.json")["T_base_obj"]),
        bench @ pack_rows(sample, "T_cam_target"),
        atol=1e-9,
    )
    previous = (work / "fixed-result.json").read_bytes()
    bad = subprocess.run(
        [
            str(engine),
            "transform",
            str(args.config),
            str(work / "fixed-object.json"),
            str(work / "fixed-result.json"),
        ],
        capture_output=True,
        text=True,
    )
    check(
        bad.returncode != 0 and (work / "fixed-result.json").read_bytes() == previous,
        "Invalid moving-rig request damaged a published result",
    )
    noise = noise_study(engine, work, reports)
    dump(reports / "noise_summary.json", noise)
    summary = {
        "dataset_doi": spec["doi"],
        "camera": quality,
        "real_handeye": physical,
        "absolute_real_handeye_error": "UNTESTED: no independent surveyed extrinsic",
        "controlled": {
            "nominal_runs": noise["nominal_acceptance_runs"],
            "worst_mm": noise["nominal_max_mm"],
            "worst_deg": noise["nominal_max_deg"],
        },
        "example_transform_id": sample["id"],
    }
    dump(reports / "validation.json", summary)
    print(
        f"Real camera mean fit/holdout {quality['fit']['mean_px']:.6f}/{quality['holdout']['mean_px']:.6f} px, "
        f"unseen-corner holdout {quality['disjoint_holdout']['mean_px']:.6f} px."
    )
    for method, v in physical["ds1_images"]["methods"].items():
        print(
            f"Real {method} holdout closure {v['holdout']['translation_rms_mm']:.4f} mm, {v['holdout']['rotation_rms_deg']:.5f} deg."
        )
        ref = v["refined"]["holdout"]
        print(
            f"  Refined robot-only reprojection {ref['robot_rms_px']:.5f} px; independent pose closure "
            f"{ref['pose_closure_rms_mm_deg'][0]:.4f} mm and {ref['pose_closure_rms_mm_deg'][1]:.5f} deg."
        )
    print(
        f"Known-truth trials {noise['trials']}; declared nominal group {noise['nominal_acceptance_runs']}/48 "
        f"under 0.5 mm, worst {noise['nominal_max_mm']:.5f} mm, {noise['nominal_max_deg']:.5f} deg."
    )


if __name__ == "__main__":
    main()
