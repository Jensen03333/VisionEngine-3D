"""Inject controlled depth and occlusion defects into one measured BOP frame, then run production replay."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def measure(build, output):
    source = Path("datasets/raw/tless_phase1/test_primesense/000014")
    camera = json.loads((source/"scene_camera.json").read_text())["2"]
    color = np.asarray(Image.open(source/"rgb/000002.png").convert("RGB"))
    original = np.asarray(Image.open(source/"depth/000002.png")).astype(np.uint16)
    mask = np.asarray(Image.open(source/"mask_visib/000002_000005.png")) != 0
    tick = camera["depth_scale"]*.001
    y, x = np.indices(original.shape)
    k = np.array(camera["cam_K"]).reshape(3, 3)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(k).T
    rot = np.array(camera["cam_R_w2c"]).reshape(3, 3)
    eye = -rot.T @ (np.array(camera["cam_t_w2c"])*.001)
    directions = rays @ rot
    world = eye + directions*(original*tick)[..., None]
    target = world[mask & (original > 0)]
    minxyz, maxxyz = target.min(0), target.max(0)
    names = ["original", "heavy_occlusion", "strong_noise", "missing_depth", "bin_corner"]
    conditions = []
    with TemporaryDirectory() as tmp:
        scene = Path(tmp)
        (scene/"rgb").mkdir()
        (scene/"depth").mkdir()
        for i, name in enumerate(names):
            rgb, depth = color.copy(), original.copy()
            if name == "heavy_occlusion":
                # Z-buffer a foreground block across the left 65% of the selected target's observed pixels.
                xs = x[mask]
                ys = y[mask]
                block = (x >= xs.min()-2) & (x <= np.quantile(xs,.65)) & (y >= ys.min()-2) & (y <= ys.max()+2)
                z = int(np.min(original[mask & (original > 0)])-round(.025/tick))
                take = block & ((original == 0) | (z < original))
                rgb[take], depth[take] = [83, 92, 95], z
            elif name == "strong_noise":
                valid = depth > 0
                rng = np.random.default_rng(2027)
                depth[valid] = np.clip(np.rint(depth[valid]+rng.normal(0,.003/tick,valid.sum())),1,65535)
            elif name == "missing_depth":
                region = mask & (x > np.quantile(x[mask],.19)) & (x < np.quantile(x[mask],.81))
                depth[region] = 0
            elif name == "bin_corner":
                # Two perpendicular finite world-space wall planes, 2 mm from observed target extremes.
                for axis in (0, 1):
                    other = 1-axis
                    with np.errstate(divide="ignore", invalid="ignore"):
                        z = (maxxyz[axis]+.002-eye[axis])/directions[...,axis]
                    pts = eye+directions*z[...,None]
                    keep = ((z > .2) & (z < 1.3) & (pts[...,2] >= 0) & (pts[...,2] <= maxxyz[2]+.045)
                            & (pts[...,other] >= minxyz[other]-.04) & (pts[...,other] <= maxxyz[other]+.004)
                            & ((depth == 0) | (z < depth*tick)))
                    depth[keep] = np.rint(z[keep]/tick)
                    rgb[keep] = [88+axis*20,98+axis*20,106+axis*20]
            Image.fromarray(rgb).save(scene/"rgb"/f"{i:06d}.png")
            Image.fromarray(depth).save(scene/"depth"/f"{i:06d}.png")
            conditions.append({"frame": i, "condition": name, "changed_depth_pixels": int(np.sum(depth != original)),
                               "changed_target_depth_pixels": int(np.sum((depth != original) & mask))})
        (scene/"scene_camera.json").write_text(json.dumps({str(i): camera for i in range(len(names))}))
        subprocess.run([str(build / "run_vision_pipeline.exe"), "--grasp", "--backend", "cuda-fp32",
                        "--scene", str(scene), "--output", str(output)], check=True, timeout=120)
    rows = [json.loads(line) for line in (output/"guidance.jsonl").read_text().splitlines()]
    if len(rows) != len(names):
        raise ValueError("Incomplete stress replay")
    for row, case in zip(rows, conditions):
        if row["frame"] != case["frame"] or (case["condition"] != "original" and not case["changed_depth_pixels"]):
            raise ValueError("Defect was not applied to the expected frame")
        case.update(instances=len(row["instances"]), candidates=len(row["candidates"]),
                    blocked=sum(c["hits"]!=0 for c in row["candidates"]), status=row["packet"]["Status"],
                    object_id=row["packet"]["ObjectID"], ms=row["ms"])
    (output/"conditions.json").write_text(json.dumps(conditions,indent=2)+"\n",encoding="utf-8")
    return conditions


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    measure(args.build.resolve(),args.output.resolve())
