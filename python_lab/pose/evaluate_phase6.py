"""Run paired native registration trials and audit every returned pose against the original CAD."""
import argparse
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import psutil
from PIL import Image

from evaluate_phase5 import (Check, DATA, FRAMES, ROOT, SCENE, measure, pose, prediction, read, read_cad,
                             require, run, save, stats, truth_pose)

ENGINES = ("fpfh", "ppf")
REFINERS = ("point", "pcl", "robust")
REPORTED = (*REFINERS, "pcl_strict")
CONDITIONS = tuple(product((37, 811, 2027), (0, 35, 60), (0., .35, .8)))


def comparison(exe, reports):
    raw = reports / "comparison.jsonl"
    pending = raw.with_suffix(".tmp")
    print("Running", exe, flush=True)
    samples = []
    start = time.perf_counter()
    with pending.open("wb") as out, (reports / "comparison-stderr.log").open("wb") as err:
        with subprocess.Popen([exe], stdout=out, stderr=err, cwd=ROOT) as child:
            process = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    memory = process.memory_info()
                except psutil.NoSuchProcess:
                    break
                samples.append(dict(time_s=time.perf_counter()-start, rss_bytes=memory.rss,
                                    peak_bytes=getattr(memory, "peak_wset", memory.rss),
                                    system_available_bytes=psutil.virtual_memory().available))
                time.sleep(.25)
            if child.wait():
                raise RuntimeError("Native comparison failed, see comparison-stderr.log")
    require(samples, "Missing benchmark memory samples")
    save(reports / "resources.json", dict(peak_observed_bytes=max(s["peak_bytes"] for s in samples),
         minimum_available_bytes=min(s["system_available_bytes"] for s in samples), samples=samples))
    rows = [json.loads(line) for line in pending.read_text(encoding="utf-8").splitlines()]
    pending.replace(raw)
    return rows


def verify_refiners(results, check, obj, truth):
    require(set(results) == set(REPORTED), "Missing refinement arm or PCL termination record")
    for result in results.values():
        check.check(result, obj, truth)
    native, strict = results["pcl"], results["pcl_strict"]
    require(native["elapsed_ms"] == strict["elapsed_ms"] and native["inliers"] == strict["inliers"],
            "Native and strict PCL views must share a single run")
    if strict["status"] == "iteration_limit":
        require(native["status"] == "converged", "Missing PCL native placement at the budget")
    else:
        require(native == strict, "PCL views differ away from the iteration budget")


def verify(rows, check, gt, info):
    real = [r for r in rows if r["kind"] == "real"]
    control = [r for r in rows if r["kind"] == "controlled"]
    keys = [(f, i) for f in FRAMES for i in range(len(gt[str(f)]))]
    require([(r["frame"], r["gt_index"]) for r in real] == keys, "Incomplete real instance list")
    require(len(control) == len(CONDITIONS) and
            {(r["seed"], r["cut_percent"], r["noise_z_mm"]) for r in control} == set(CONDITIONS),
            "Incomplete controlled factorial design")
    require(len(rows) == len(real) + len(control), "Unknown input kind")
    for r in rows:
        obj = r["object_id"]
        truth = pose(r["truth"])
        require(r["indexed_pairs"] > 0 and r["ppf_index_ms"] > 0 and r["fpfh_index_ms"] > 0
                and r["pcl_version"] == "1.14.1", "Unverified model index or PCL version")
        if r["kind"] == "real":
            f, i = str(r["frame"]), r["gt_index"]
            require(gt[f][i]["obj_id"] == obj and np.array_equal(truth, truth_pose(gt[f][i]))
                    and abs(r["visible_fraction"] - info[f][i]["visib_fract"]) < 1e-10, "Incorrect real reference")
        else:
            require(obj == 22 and r["visible"] == 10000 * (100-r["cut_percent"]) // 100
                    and r["clutter"] == (r["visible"]+7)//8 and r["scene_points"] == r["visible"]+r["clutter"],
                    "Incorrect independent CAD observation")
            error = measure(check.vertices[obj], check.catalog[obj], r["perturbed_initial"], truth)
            require(4.12 < error["translation_mm"] < 4.13 and 6.87 < error["rotation_deg"] < 6.88,
                    "Incorrect common refinement seed")
            verify_refiners(r["from_perturbation"], check, obj, truth)
        for engine in ENGINES:
            path = r[engine]
            check.check(path["coarse"], obj, truth)
            require((path["fine"] is None) == (path["coarse"]["T_cam_obj"] is None), "Invalid handoff")
            if path["fine"] is not None:
                verify_refiners(path["fine"], check, obj, truth)
    return real, control


def group(rows):
    summary = {}
    for engine in ENGINES:
        coarse = [r[engine]["coarse"] for r in rows]
        summary[engine] = stats(coarse)
        for method in REPORTED:
            fine = [r[engine]["fine"][method] if r[engine]["fine"] else None for r in rows]
            result = stats(fine)
            ms = [c["elapsed_ms"] + (f["elapsed_ms"] if f else 0.) for c, f in zip(coarse, fine)]
            if ms:
                result["registration_ms_per_instance"] = dict(mean=float(np.mean(ms)), p95=float(np.percentile(ms, 95)))
            if rows and rows[0]["kind"] == "real":
                frame_ms = {}
                for r, elapsed in zip(rows, ms):
                    frame = r["frame"]
                    frame_ms[frame] = frame_ms.get(frame, 0.) + elapsed
                result["registration_ms_by_frame"] = frame_ms
                result["mean_registration_ms_per_frame"] = float(np.mean(list(frame_ms.values())))
            summary[engine + "+" + method] = result
    if rows and rows[0]["kind"] == "controlled":
        summary["from_perturbation"] = {method: stats([r["from_perturbation"][method] for r in rows])
                                        for method in REPORTED}
    return summary


def replay(exe, work, reports, real, gt, check):
    # Exercise the normal public entry point, including real detector output without annotation files.
    annotated = work / "ppf-official"
    run([exe, "--pose-engine", "ppf", "--output", annotated], reports / "replay.log")
    result = read(annotated / "summary.json")
    require({m["object_id"] for m in result["ppf_model_indices"]} == set(check.catalog) and
            all(m["prepare_ms"] > 0 and m["indexed_pairs"] > 0 for m in result["ppf_model_indices"]),
            "CAD indexing before camera replay was incomplete")
    require([f["frame_id"] for f in result["frames"]] == FRAMES, "Production replay omitted a frame")
    lookup = {(r["frame"], r["gt_index"]): r for r in real}
    count = 0
    for f in result["frames"]:
        for item in f["instances"]:
            r = lookup[(f["frame_id"], item["gt_index"])]
            actual = item["registration"]
            fine = r["ppf"]["fine"]
            require(actual["engine"] == "ppf", "Wrong production estimator")
            for stage, expected in (("coarse", r["ppf"]["coarse"]), ("fine", fine["robust"] if fine else None)):
                got = actual[stage]
                require((got is None) == (expected is None), "Replay handoff differs")
                if expected:
                    check.check(got, r["object_id"], r["truth"])
                    require(got["status"] == expected["status"], "Replay status differs")
                    if expected["T_cam_obj"]:
                        np.testing.assert_allclose(got["T_cam_obj"], expected["T_cam_obj"], rtol=0, atol=1e-11)
            count += 1
    require(count == len(real), "Replay lost instances")
    save(reports / "ppf-official.json", result)
    with TemporaryDirectory(dir=work) as temp:
        scene = Path(temp)
        for folder in ("rgb", "depth"):
            shutil.copytree(SCENE / folder, scene / folder)
        shutil.copy2(SCENE / "scene_camera.json", scene)
        out = work / "ppf-predicted"
        run([exe, "--pose-engine", "ppf", "--backend", "cpu", "--scene", scene, "--output", out],
            reports / "predicted.log")
        pred = read(out / "summary.json")
        save(reports / "ppf-predicted.json", pred)
        return prediction(pred, out, gt, check)


def render(rows, info, check, path):
    """Overlay predicted full CAD silhouettes on the real calibrated images, including failed instances."""
    cameras = read(SCENE / "scene_camera.json")
    meshes = {obj: read_cad(DATA / meta["cad"]) for obj, meta in check.catalog.items()}
    colors = {"hit": "#16d7a6", "miss": "#ff9157", "absent": "#ffe771"}
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.35))
    for col, frame in enumerate(FRAMES):
        image = np.array(Image.open(SCENE / "rgb" / f"{frame:06}.png").convert("RGB"))
        k = np.asarray(cameras[str(frame)]["cam_K"]).reshape(3, 3)
        boxes = np.asarray([x["bbox_visib"] for x in info[str(frame)]])
        valid = boxes[(boxes[:, 2:] > 0).all(axis=1)]
        lo = np.maximum(0, valid[:, :2].min(axis=0) - 14)
        hi = np.minimum(image.shape[1::-1], (valid[:, :2] + valid[:, 2:]).max(axis=0) + 14)
        instances = [r for r in rows if r["frame"] == frame]
        for ax, (engine, method) in zip(axes[:, col], (("ppf", "robust"), ("fpfh", "pcl"))):
            ax.imshow(image)
            hits = 0
            for r in instances:
                fine = r[engine]["fine"]
                result = fine[method] if fine else None
                if not result or not result["T_cam_obj"]:
                    x, y, w, h = boxes[r["gt_index"]]
                    if w > 0 and h > 0:
                        ax.plot(x+w/2, y+h/2, "x", c=colors["absent"], ms=9, mew=2)
                    continue
                ok = result["error"]["below_0_1d"]
                hits += int(ok)
                v, faces = meshes[r["object_id"]]
                t = pose(result["T_cam_obj"])
                uvz = (v @ t[:3, :3].T + t[:3, 3]) @ k.T
                require((uvz[:, 2] > 0).all(), "CAD lies behind the camera")
                uv = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(np.int32)
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                for tri in uv[faces]:
                    cv2.fillConvexPoly(mask, tri, 1)
                outlines, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for contour in outlines:
                    line = np.vstack((contour[:, 0, :], contour[0, 0, :]))
                    ax.plot(line[:, 0], line[:, 1], lw=1.15, c=colors["hit" if ok else "miss"])
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(hi[1], lo[1])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"Frame {frame:06}    |    {hits}/{len(instances)}", fontsize=11, loc="left")
    axes[0, 0].set_ylabel("PPF + robust plane ICP", fontsize=10)
    axes[1, 0].set_ylabel("FPFH + RANSAC + PCL ICP", fontsize=10)
    fig.suptitle("T-LESS scene 14  /  Estimated CAD silhouettes", x=.055, ha="left", fontsize=16)
    handles = [Line2D([], [], color=colors["hit"], lw=3, label="ADD / ADD-S < 0.1d"),
               Line2D([], [], color=colors["miss"], lw=3, label="Outside threshold"),
               Line2D([], [], color=colors["absent"], marker="x", lw=0, mew=2, label="No final pose")]
    legend = fig.legend(handles=handles, loc="lower center", ncol=3, facecolor="#202b36", framealpha=1)
    for label in legend.get_texts():
        label.set_color("white")
    fig.tight_layout(rect=[.025, .065, 1, .96])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=ROOT / "assets/phase6/tless_registration.png")
    args = parser.parse_args()
    build, reports = args.build.resolve(), args.reports.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    work = build / "phase6-output"
    work.mkdir(exist_ok=True)
    run([sys.executable, "-s", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"],
        reports / "python-tests.log")
    ext = ".exe" if sys.platform == "win32" else ""
    rows = comparison(build / ("run_phase6_comparison" + ext), reports)
    gt, info = read(SCENE / "scene_gt.json"), read(SCENE / "scene_gt_info.json")
    check = Check()
    real, control = verify(rows, check, gt, info)
    official, controlled = group(real), group(control)
    pred = replay(build / ("run_vision_pipeline" + ext), work, reports, real, gt, check)
    conditions = [{"cut_percent": cut, "noise_z_mm": z, "arms": group(
        [r for r in control if r["cut_percent"] == cut and r["noise_z_mm"] == z])}
        for cut, z in product((0, 35, 60), (0., .35, .8))]
    symmetries = {s: group([r for r in real if check.catalog[r["object_id"]]["symmetry"] == s])
                  for s in ("asymmetric", "discrete_symmetric", "continuous_symmetric")}
    require(sum(grouped["ppf"]["total"] for grouped in symmetries.values()) == len(real)
            and all(grouped["ppf"]["total"] > 0 for grouped in symmetries.values()), "Incomplete symmetry partition")
    visibility = {name: group([r for r in real if lo <= r["visible_fraction"] < hi])
                  for name, lo, hi in (("heavy", 0, .3), ("partial", .3, .7), ("clear", .7, 1.01))}
    image = args.image.resolve()
    render(real, info, check, image)
    recovery = controlled["ppf+robust"]
    # Apply the Phase 5 controlled recovery tolerances after a genuine global PPF initialization.
    gate = (recovery["passed"] == len(CONDITIONS) and recovery["translation_mm"]["max"] < .5
            and recovery["rotation_deg"]["max"] < 1 and pred["passed"] > 0
            and all(official[e+"+"+m]["passed"] > 0 for e in ENGINES for m in REFINERS)
            and all(controlled["from_perturbation"][m]["passed"] > 0 for m in REFINERS))
    save(reports / "acceptance.json", dict(passed=gate, pcl_version=rows[0]["pcl_version"], official_masks=official,
         by_symmetry=symmetries, by_visibility=visibility, controlled=controlled, conditions=conditions,
         predicted_masks=pred, maximum_independent_difference=check.discrepancy,
         rendering=(image.relative_to(ROOT) if image.is_relative_to(ROOT) else image).as_posix()))
    for title, result in (("T-LESS official masks", official), ("Independent CAD observations", controlled)):
        for name in ("ppf+robust", "fpfh+pcl"):
            data = result[name]
            print(f'{title}: {name} {data["passed"]}/{data["total"]}  poses={data["poses"]}  '
                  f'mean registration={data["registration_ms_per_instance"]["mean"]:.2f} ms/instance')
    print(f'Predicted-mask PPF recall {pred["passed"]}/{pred["ground_truth"]}; independent maxima {check.discrepancy}')
    if not gate:
        raise RuntimeError("Phase 6 measurement gate failed")


if __name__ == "__main__":
    main()

