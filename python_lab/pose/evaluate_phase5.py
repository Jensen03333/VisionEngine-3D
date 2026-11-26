"""Exercise the native Phase 5 entry points and recompute their errors from original BOP vertices."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from synthetic_scene import read_cad

DATA = ROOT / "datasets/raw/tless_phase1"
SCENE = DATA / "test_primesense/000014"
FRAMES = [2, 253, 493]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args, log):
    print("Running", subprocess.list2cmdline(list(map(str, args))), flush=True)
    with log.open("wb") as stream:
        proc = subprocess.run(list(map(str, args)), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Exit {proc.returncode}, see {log}")


def pose(value):
    matrix = np.asarray(value, dtype=float).reshape(4, 4)
    r = matrix[:3, :3]
    require(np.isfinite(matrix).all() and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            and np.max(np.abs(r.T @ r - np.eye(3))) < 1e-6 and abs(np.linalg.det(r) - 1) < 1e-6,
            "Malformed 6D pose")
    return matrix


def truth_pose(annotation):
    m = np.eye(4)
    m[:3, :3] = np.asarray(annotation["cam_R_m2c"]).reshape(3, 3)
    m[:3, 3] = .001 * np.asarray(annotation["cam_t_m2c"])
    return pose(m)


def measure(vertices, metadata, estimated, truth):
    a = pose(estimated)
    b = pose(truth)
    p = vertices @ a[:3, :3].T + a[:3, 3]
    q = vertices @ b[:3, :3].T + b[:3, 3]
    asymmetric = metadata["symmetry"] == "asymmetric"
    distances = np.linalg.norm(q - p, axis=1) if asymmetric else cKDTree(p).query(q, k=1)[0]
    translation = float(1000 * np.linalg.norm(a[:3, 3] - b[:3, 3]))
    delta = Rotation.from_matrix(a[:3, :3]).inv() * Rotation.from_matrix(b[:3, :3])
    mean = float(np.mean(distances))
    return dict(metric="ADD" if asymmetric else "ADD-S", translation_mm=translation,
                rotation_deg=float(np.degrees(delta.magnitude())), distance_mm=1000 * mean,
                below_0_1d=mean < .1 * metadata["diameter_m"])


class Check:
    def __init__(self):
        self.catalog = yaml.safe_load((ROOT / "config/objects_meta.yaml").read_text(encoding="utf-8"))["objects"]
        self.vertices = {}
        for obj, meta in self.catalog.items():
            require(meta["model_scale_to_m"] == .001, "Expected original T-LESS CAD in millimetres")
            self.vertices[obj] = read_cad(DATA / meta["cad"])[0]
        self.discrepancy = {key: 0. for key in ("translation_mm", "rotation_deg", "distance_mm")}

    def check(self, result, obj, truth=None):
        require(np.isfinite(result["elapsed_ms"]) and result["elapsed_ms"] >= 0, "Invalid timer")
        n, total = result["inliers"], result["model_points"]
        require(0 <= n <= total and abs(result["fitness"] - (n / total if total else 0)) < 1e-10, "Invalid overlap")
        for key in ("rmse_mm", "plane_rmse_mm"):
            value = result[key]
            require((value is None and not n) or (n and value is not None and np.isfinite(value) and value >= 0),
                    "Invalid inlier RMSE")
        ok = result["status"] in ("converged", "consensus")
        require(ok == (result["T_cam_obj"] is not None), "Failure exposed a pose or success omitted it")
        if ok:
            pose(result["T_cam_obj"])
        if not ok or truth is None:
            require(result["error"] is None, "Missing pose or reference must have null error")
            return
        require(n >= 6, "Missing geometric support")
        expected = measure(self.vertices[obj], self.catalog[obj], result["T_cam_obj"], truth)
        actual = result["error"]
        require(all(actual[k] == expected[k] for k in ("metric", "below_0_1d")), "Wrong metric or recall decision")
        for key, tolerance in (("translation_mm", 2e-7), ("distance_mm", 2e-7), ("rotation_deg", 2e-6)):
            diff = abs(expected[key] - actual[key])
            require(diff < tolerance, f"{key} independent error {diff}")
            self.discrepancy[key] = max(self.discrepancy[key], diff)


def stats(rows):
    ran = [r for r in rows if r]
    scored = [r["error"] for r in ran if r["error"]]
    summary = dict(total=len(rows), timed=len(ran), poses=len(scored),
                   passed=sum(e["below_0_1d"] for e in scored),
                   status=dict(Counter(r["status"] if r else "no_coarse_pose" for r in rows)))
    for field in ("translation_mm", "rotation_deg", "distance_mm"):
        values = [e[field] for e in scored]
        summary[field] = dict(median=float(np.median(values)), max=max(values)) if values else None
    times = [r["elapsed_ms"] for r in ran]
    summary["ms"] = dict(mean=float(np.mean(times)), p95=float(np.percentile(times, 95))) if times else None
    return summary


def controlled(exe, reports, check):
    path = reports / "controlled.jsonl"
    run([exe], path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = set(product((37, 811, 2027), (0, 35, 60), (0., .35, .8), ("huber", "tukey")))
    keys = {(r["seed"], r["cut_percent"], r["noise_z_mm"], r["kernel"]) for r in rows}
    require(keys == expected and len(rows) == len(keys), "Missing controlled conditions")
    initial = []
    for r in rows:
        obj = r["object_id"]
        require(obj == 22 and r["clutter"] > 0 and r["visible"] > 0, "Invalid CAD trial")
        check.check(r["fine"], obj, r["truth"])
        initial.append(measure(check.vertices[obj], check.catalog[obj], r["initial"], r["truth"]))
    gate = all(r["fine"]["status"] == "converged" and r["fine"]["error"]["translation_mm"] < .5
               and r["fine"]["error"]["rotation_deg"] < 1. and r["fine"]["error"]["below_0_1d"] for r in rows)
    require(all(4 < e["translation_mm"] < 4.2 and 6.8 < e["rotation_deg"] < 7 for e in initial),
            "Unexpected starting perturbation")
    by_kernel = {k: stats([r["fine"] for r in rows if r["kernel"] == k]) for k in ("huber", "tukey")}
    groups = [{ "cut_percent": cut, "noise_z_mm": z, "kernel": k,
                **stats([r["fine"] for r in rows if (r["cut_percent"], r["noise_z_mm"], r["kernel"]) == (cut, z, k)])}
              for cut, z, k in product((0, 35, 60), (0., .35, .8), ("huber", "tukey"))]
    return dict(passed=gate, initial_translation_mm=initial[0]["translation_mm"],
                initial_rotation_deg=initial[0]["rotation_deg"], kernels=by_kernel, conditions=groups)


def registrations(instance, check, truth=None):
    reg = instance["registration"]
    for key in ("coarse", "fine"):
        stage = reg[key]
        if stage:
            check.check(stage, instance["object_id"], truth)
    require((reg["coarse"]["status"] == "consensus") == (reg["fine"] is not None), "Broken coarse/fine handoff")
    return reg


def ground_truth(replay, check, gt, info):
    require([f["frame_id"] for f in replay["frames"]] == FRAMES, "Unexpected scene subset")
    observed = []
    for frame in replay["frames"]:
        key = str(frame["frame_id"])
        require(len(frame["instances"]) == len(gt[key]), "Missing real GT instance")
        for i, (instance, annotation) in enumerate(zip(frame["instances"], gt[key])):
            require(instance["gt_index"] == i and instance["object_id"] == annotation["obj_id"],
                    "Misaligned instance")
            reg = registrations(instance, check, truth_pose(annotation))
            observed.append((annotation["obj_id"], info[key][i]["visib_fract"], reg))
    summary = {}
    for stage in ("coarse", "fine"):
        summary[stage] = stats([reg[stage] for _, _, reg in observed])
        summary[stage]["by_metric"] = {
            k: stats([reg[stage] for obj, _, reg in observed if (check.catalog[obj]["symmetry"] == "asymmetric") == (k == "ADD")])
            for k in ("ADD", "ADD-S")}
        summary[stage]["by_visibility"] = {
            name: stats([reg[stage] for _, visible, reg in observed if low <= visible < high])
            for name, low, high in (("heavy", 0, .3), ("partial", .3, .7), ("clear", .7, 1.01))}
    return summary


def prediction(replay, directory, gt, check):
    require([f["frame_id"] for f in replay["frames"]] == FRAMES, "Missing prediction frame")
    matches = []
    passed = count = produced = 0
    for frame in replay["frames"]:
        frame_id = frame["frame_id"]
        annotations = gt[str(frame_id)]
        masks = [np.asarray(Image.open(SCENE / "mask_visib" / f"{frame_id:06}_{j:06}.png")) > 0
                 for j in range(len(annotations))]
        used = set()
        require(frame["mask_source"] == "prediction", "Expected prediction in unlabeled scene")
        for det in sorted(frame["instances"], key=lambda d: -d["score"]):
            reg = registrations(det, check)
            obj, index = det["object_id"], det["prediction_index"]
            count += 1
            produced += int(reg["fine"] is not None and reg["fine"]["status"] == "converged")
            file = directory / replay["cloud_directory"] / f"{frame_id:06}/prediction_{index:06}_obj_{obj:06}.pgm"
            m = np.asarray(Image.open(file)) > 0
            choices = [(np.count_nonzero(m & mask) / max(1, np.count_nonzero(m | mask)), j)
                       for j, mask in enumerate(masks) if j not in used and annotations[j]["obj_id"] == obj]
            iou, j = max(choices, default=(0., -1))
            if iou < .5:
                continue
            used.add(j)
            error = None
            if reg["fine"] and reg["fine"]["T_cam_obj"]:
                error = measure(check.vertices[obj], check.catalog[obj], reg["fine"]["T_cam_obj"], truth_pose(annotations[j]))
                passed += int(error["below_0_1d"])
            matches.append(dict(frame=frame_id, prediction=index, gt_index=j, object_id=obj, iou=iou, error=error))
    return dict(ground_truth=sum(len(v) for v in gt.values()), predictions=count, converged=produced,
                paired=len(matches), passed=passed, matching="same-class one-to-one, confidence order, mask IoU >= 0.5",
                matches=matches)


def replay_runs(exe, work, reports, check):
    gt, info = read(SCENE / "scene_gt.json"), read(SCENE / "scene_gt_info.json")
    annotated = work / "official-masks"
    run([exe, "--pose", "--output", annotated], reports / "real-replay.log")
    replay = read(annotated / "summary.json")
    save(reports / "real-replay.json", replay)
    real = ground_truth(replay, check, gt, info)
    with TemporaryDirectory(dir=work) as tmp:
        scene = Path(tmp)
        for folder in ("rgb", "depth"):
            shutil.copytree(SCENE / folder, scene / folder)
        shutil.copy2(SCENE / "scene_camera.json", scene)
        predicted_dir = work / "predictions"
        run([exe, "--pose", "--backend", "cpu", "--scene", scene, "--output", predicted_dir],
            reports / "predicted-replay.log")
        predicted = read(predicted_dir / "summary.json")
        save(reports / "predicted-replay.json", predicted)
        masks = prediction(predicted, predicted_dir, gt, check)

        # Change the pose reference but preserve the image, instance identity and mask.
        f = replay["frames"][0]
        instance = next(d for d in f["instances"] if d["registration"]["fine"] and
                        d["registration"]["fine"]["T_cam_obj"] is not None)
        i, frame_id = instance["gt_index"], f["frame_id"]
        gt[str(frame_id)][i]["cam_t_m2c"] = [1000, 2000, 3000]
        save(scene / "scene_gt.json", gt)
        shutil.copytree(SCENE / "mask_visib", scene / "mask_visib")
        changed = work / "changed-reference"
        run([exe, "--pose", "--scene", scene, "--output", changed, "--frame", frame_id, "--instance", i],
            reports / "changed-reference.log")
        other = read(changed / "summary.json")["frames"][0]["instances"][0]
        reg = registrations(other, check, truth_pose(gt[str(frame_id)][i]))
        differences = [float(np.max(np.abs(pose(reg[s]["T_cam_obj"]) - pose(instance["registration"][s]["T_cam_obj"]))))
                       for s in ("coarse", "fine")]
        require(max(differences) == 0 and reg["fine"]["error"]["translation_mm"] > 1000, "Ground truth influenced estimation")
        audit = dict(frame=frame_id, gt_index=i, max_matrix_difference=differences,
                     changed_translation_mm=reg["fine"]["error"]["translation_mm"])
    return real, masks, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    args = parser.parse_args()
    build, reports = args.build.resolve(), args.reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    work = build / "phase5-output"
    work.mkdir(exist_ok=True)
    run([sys.executable, "-s", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        reports / "python-tests.log")
    check = Check()
    suffix = ".exe" if sys.platform == "win32" else ""
    control = controlled(build / ("run_benchmark_suite" + suffix), reports, check)
    real, predicted, audit = replay_runs(build / ("run_vision_pipeline" + suffix), work, reports, check)
    passed = (control["passed"] and real["fine"]["total"] == 21 and real["fine"]["passed"] > 0
              and predicted["paired"] > 0)
    save(reports / "acceptance.json", dict(passed=passed, controlled=control, official_masks=real,
         predicted_masks=predicted, changed_reference=audit, maximum_independent_difference=check.discrepancy))
    print(f'controlled={control["passed"]} official_mask_recall={real["fine"]["passed"]}/21 '
          f'predicted_mask_recall={predicted["passed"]}/21 independent_max={check.discrepancy}')
    if not passed:
        raise RuntimeError("Phase 5 acceptance criteria failed")


if __name__ == "__main__":
    main()
