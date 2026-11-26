"""Render one T-LESS CAD mesh on the CPU and plant reproducible depth defects."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HEIGHT, WIDTH = 144, 192
FOCAL = 640.0
CX, CY = (WIDTH - 1) / 2, (HEIGHT - 1) / 2
PLANE_Z = 0.72
TICK = 0.0001


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_cad(path):
    with path.open(encoding="ascii") as file:
        sizes = {}
        for line in file:
            if line.startswith("element "):
                _, name, count = line.split()
                sizes[name] = int(count)
            if line.strip() == "end_header":
                break
        vertices = np.array([list(map(float, next(file).split()[:3])) for _ in range(sizes["vertex"])]) * 0.001
        faces = np.array([list(map(int, next(file).split())) for _ in range(sizes["face"])])
    if not np.all(faces[:, 0] == 3):
        raise ValueError("The reference CAD must be triangulated")
    return vertices, faces[:, 1:]


def rotation():
    x, y, z = np.radians([31, -19, 24])
    c, s = np.cos, np.sin
    rx = [[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]]
    ry = [[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]
    rz = [[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]
    return np.array(rz) @ ry @ rx


def rasterize(vertices, faces):
    r = rotation()
    rotated = vertices @ r.T
    t = np.array([0.001, -0.001, PLANE_Z - np.max(rotated[:, 2])])
    v = rotated + t
    screen = v[:, :2] / v[:, 2, None] * FOCAL + [CX, CY]
    depth = np.full((HEIGHT, WIDTH), PLANE_Z)
    rgb = np.full((HEIGHT, WIDTH, 3), [90.0, 100.0, 112.0])
    light = np.array([-0.3, -0.35, -0.88])
    for face in faces:
        p = screen[face]
        left, top = np.maximum(np.ceil(p.min(axis=0)).astype(int), [0, 0])
        right, bottom = np.minimum(np.floor(p.max(axis=0)).astype(int), [WIDTH - 1, HEIGHT - 1])
        if top > bottom or left > right:
            continue
        ab, ac = p[1] - p[0], p[2] - p[0]
        denom = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(denom) < 1e-8:
            continue
        yy, xx = np.mgrid[top:bottom+1, left:right+1]
        dx, dy = xx - p[0, 0], yy - p[0, 1]
        w1 = (dx * ac[1] - dy * ac[0]) / denom
        w2 = (ab[0] * dy - ab[1] * dx) / denom
        w0 = 1 - w1 - w2
        z = 1.0 / (w0/v[face[0], 2] + w1/v[face[1], 2] + w2/v[face[2], 2])
        region = np.s_[top:bottom+1, left:right+1]
        hit = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (z < depth[region])
        edge1, edge2 = v[face[1]]-v[face[0]], v[face[2]]-v[face[0]]
        normal = np.cross(edge1, edge2)
        shade = 0.48 + 0.52 * abs(normal @ light) / max(np.linalg.norm(normal), 1e-14)
        depth[region][hit] = z[hit]
        rgb[region][hit] = np.array([186, 177, 159]) * shade
    return depth, rgb, r, t


def adjacent(mask):
    padded = np.pad(mask, 1)
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).any(axis=(-1, -2))


def bbox(mask):
    yy, xx = np.nonzero(mask)
    return [int(xx.min()), int(yy.min()), int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1]


def save_depth(path, z):
    Image.fromarray(np.rint(z / TICK).astype(np.uint16)).save(path)


def save_mask(path, m):
    Image.fromarray(np.uint8(m) * 255).save(path)


def generate(dataset, output, seed):
    rng = np.random.default_rng(seed)
    for folder in ("rgb", "depth", "mask_visib", "truth"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    cad = "models_cad/obj_000019.ply"
    depth, rgb, r, t = rasterize(*read_cad(dataset / cad))
    obj = depth < PLANE_Z - 1e-8
    dx, dy = rng.integers(-6, 7, size=2)
    patch = np.zeros_like(obj)
    patch[59+dy:89+dy, 106+dx:133+dx] = True
    depth[patch] = 0.59
    rgb[patch] = [100, 121, 141]
    visible = obj & ~patch
    clean = depth.copy()
    # The surrounding tabletop must be present and separated by both depth gates.
    candidates = visible & adjacent(~obj & ~patch) & (depth < PLANE_Z-0.040)
    planted = np.zeros_like(obj)
    for y, x in rng.permutation(np.argwhere(candidates)):
        if not planted[max(0,y-3):y+4, max(0,x-3):x+4].any():
            planted[y, x] = True
            if planted.sum() == 24:
                break
    if planted.sum() < 10:
        raise ValueError("Too few independent silhouette samples")
    depth += rng.normal(0.0, 0.00065, depth.shape)
    depth[planted] = (clean[planted] + PLANE_Z) / 2
    edge_holes = adjacent((visible & adjacent(~visible)) & (rng.random(depth.shape) < 0.045))
    holes = ((rng.random(depth.shape) < 0.009) | edge_holes) & ~adjacent(planted)
    depth[holes] = 0
    illumination = rng.uniform(0.83, 1.12) + np.linspace(-0.08, 0.08, WIDTH)[None, :, None]
    rgb = np.clip(rgb * illumination + rng.normal(0, 1, rgb.shape), 0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(output / "rgb/000000.png")
    save_depth(output / "depth/000000.png", depth)
    save_depth(output / "truth/depth_reference.png", clean)
    save_mask(output / "mask_visib/000000_000000.png", visible)
    save_mask(output / "truth/planted_flying.png", planted)
    save_mask(output / "truth/dropout.png", holes)
    write_json(output / "scene_camera.json", {"0": {"cam_K": [FOCAL,0,CX,0,FOCAL,CY,0,0,1], "depth_scale": TICK*1000}})
    write_json(output / "scene_gt.json", {"0": [dict(obj_id=19, cam_R_m2c=r.ravel().tolist(), cam_t_m2c=(t*1000).tolist())]})
    write_json(output / "scene_gt_info.json", {"0": [dict(bbox_obj=bbox(obj), bbox_visib=bbox(visible),
               px_count_all=int(obj.sum()), px_count_valid=int((obj & ~holes).sum()), px_count_visib=int(visible.sum()),
               visib_fract=float(visible.sum()/obj.sum()))]})
    write_json(output / "provenance.json", dict(synthetic=True, seed=seed, cad=cad, source="T-LESS, CC BY 4.0",
               gaussian_sigma_m=0.00065, plane_z_m=PLANE_Z, occluded_pixels=int((obj & patch).sum()),
               dropout_pixels=int(holes.sum()), planted_flying=int(planted.sum())))
    print(f"Rendered CAD 19 with {planted.sum()} planted flying pixels and {holes.sum()} depth holes (seed {seed}).")


def check(output, replay, report):
    summary = json.loads((replay / "summary.json").read_text())
    frame, = summary["frames"]
    detected = np.asarray(Image.open(replay / summary["cloud_directory"] / "000000/flying.pgm")) > 0
    planted = np.asarray(Image.open(output / "truth/planted_flying.png")) > 0
    holes = np.asarray(Image.open(output / "truth/dropout.png")) > 0
    both = int((detected & planted).sum())
    recall = float(both/planted.sum())
    all_detected = int(detected.sum())
    data = dict(synthetic=True, source=json.loads((output / "provenance.json").read_text()), detected=all_detected,
                detected_planted=both, detected_elsewhere=all_detected-both, planted_recall=recall,
                holes_marked_as_flying=int((detected & holes).sum()), clean_points=frame["counts"]["normals"])
    if (recall < 0.9 or frame["invalid"] != int(holes.sum()) or frame["flying"] != all_detected
            or data["holes_marked_as_flying"] or frame["instances"][0]["status"] != "ok" or not frame["plane"]["detected"]):
        raise ValueError(f"Controlled fixture failed: {data}")
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, data)
    print(f"Detected {both}/{planted.sum()} planted flying pixels. Other detections: {all_detected-both}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT/"datasets/raw/tless_phase1")
    parser.add_argument("--output", type=Path, required=True, help="Synthetic BOP scene directory")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--check-run", type=Path, help="Read an existing C++ replay and measure planted-pixel detection")
    parser.add_argument("--report", type=Path, default=ROOT/"reports/phase1/synthetic.json")
    args = parser.parse_args()
    if args.check_run:
        check(args.output, args.check_run, args.report)
    else:
        generate(args.dataset, args.output, args.seed)


if __name__ == "__main__":
    main()
