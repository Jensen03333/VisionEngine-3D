"""Replay predicted RGB-D grasps, receive both wire formats and independently audit the geometry."""
import argparse
import json
import math
import socket
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation


def capture(exe, output, fmt, frame=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        listener.settimeout(60)
        args = [str(exe), "--grasp", "--backend", "cpu", "--output", str(output),
                "--tcp-host", "127.0.0.1", "--tcp-port", str(listener.getsockname()[1]), "--wire-format", fmt]
        if frame is not None:
            args += ["--frame", str(frame)]
        # Only three one-line packets are sent, each on its own connection.
        subprocess.run(args, check=True, timeout=180)
        rows = [json.loads(line) for line in (output / "guidance.jsonl").read_text().splitlines()]
        for row in rows:
            with listener.accept()[0] as conn:
                with conn.makefile("rb") as stream:
                    data = stream.read()
            assert data.endswith(b"\r\n") and data.count(b"\n") == 1
            assert (json.loads(data) == row["packet"] if fmt == "json" else data[:-2].decode() == row["ascii"])
        return rows


def verify_calibrated_base(exe, directory, row):
    output = directory / "calibrated"
    config = directory / "base.json"
    frame = row["frame"]
    base = np.array(row["T_base_cam"]).reshape(4, 4)
    base[0, 3] += .01
    entry = {"T_base_cam": base.ravel().tolist()}
    args = [str(exe), "--grasp", "--backend", "cpu", "--frame", str(frame),
            "--base-camera", str(config), "--output", str(output)]
    for layout in (entry, {"frames": {str(frame): entry}}):
        config.write_text(json.dumps({"length_unit": "m", **layout}), encoding="utf-8")
        subprocess.run(args, check=True, timeout=90)
        actual = json.loads((output / "guidance.jsonl").read_bytes())
        assert actual["base_source"] == "calibrated_base"
        np.testing.assert_allclose(actual["T_base_cam"], base.ravel(), atol=1e-12, rtol=0)
        expected = dict(row["packet"])
        expected["X_mm"] += 10.
        for key,value in expected.items():
            np.testing.assert_allclose(actual["packet"][key], value, atol=1.1e-6, rtol=0)
    published = (output / "guidance.jsonl").read_bytes()
    config.write_text(json.dumps({"length_unit": "mm", **entry}), encoding="utf-8")
    invalid = subprocess.run(args, capture_output=True, timeout=90)
    assert invalid.returncode != 0 and b"metres" in invalid.stderr
    assert (output / "guidance.jsonl").read_bytes() == published
    return {"fixed_and_per_frame_x_shift_mm": 10, "invalid_units_preserved_published_file": True}


def audit(row, camera, depth_file, t):
    base = np.array(row["T_base_cam"]).reshape(4, 4)
    cam_world = np.eye(4)
    cam_world[:3, :3] = np.array(camera["cam_R_w2c"]).reshape(3, 3)
    cam_world[:3, 3] = np.array(camera["cam_t_w2c"]) * .001
    np.testing.assert_allclose(base @ cam_world, np.eye(4), atol=3e-6)
    k = np.array(camera["cam_K"]).reshape(3, 3)
    depth = np.asarray(Image.open(depth_file))
    y, x = np.nonzero(depth)
    xyz = np.column_stack((x, y, np.ones(len(y)))) @ np.linalg.inv(k).T
    xyz *= (depth[y, x].astype(float) * (camera["depth_scale"] * .001)).astype(np.float32)[:, None]
    assert len(xyz) == row["obstacle_points"]
    xyz = xyz @ base[:3, :3].T + base[:3, 3]
    clear, rejected = 0, 0
    for c in row["candidates"]:
        tcp = np.array(c["T_base_tcp"]).reshape(4, 4)
        w, side = c["opening_m"], t["finger_m"]
        root = t["tip_beyond_tcp_m"] - t["finger_length_m"]
        # Direct brute-force test on the full depth image. A line sweep extrudes the z interval.
        local = (xyz - tcp[:3, 3]) @ tcp[:3, :3]
        distance2 = np.full(len(xyz), np.inf)
        for lo_x, hi_x, z1, z2 in [(-w/2-side, -w/2, root, t["tip_beyond_tcp_m"]),
                                    (w/2, w/2+side, root, t["tip_beyond_tcp_m"]),
                                    (-w/2-side, w/2+side, root-t["palm_m"], root)]:
            lo = [lo_x, -.5*t["pad_depth_m"], z1-t["approach_m"]]
            hi = [hi_x, .5*t["pad_depth_m"], z2]
            delta = np.maximum(0., np.maximum(lo-local, local-hi))
            np.minimum(distance2, np.einsum("ij,ij->i", delta, delta), out=distance2)
        hits = np.count_nonzero(distance2 <= (t["guard_m"]+1e-12)**2)
        assert hits == c["hits"], (row["frame"], c["seed"], hits, c["hits"])
        assert abs(min(math.sqrt(distance2.min()), t["clearance_cap_m"])-c["clearance_m"]) < 1e-9
        assert abs(np.dot(c["factors"], t["weights"])-c["score"]) < 1e-10
        if hits:
            rejected += 1
        else:
            clear += 1
    valid = [c for c in row["candidates"] if not c["hits"]]
    packet = row["packet"]
    assert packet["Status"] == bool(valid)
    if valid:
        best = max(valid, key=lambda c: c["score"])
        tcp = np.array(best["T_base_tcp"]).reshape(4, 4)
        np.testing.assert_allclose([packet[k] for k in ("X_mm", "Y_mm", "Z_mm")], tcp[:3, 3]*1000, atol=1e-6)
        rotation = Rotation.from_euler("xyz", [packet[k] for k in ("Rx_deg","Ry_deg","Rz_deg")], degrees=True)
        np.testing.assert_allclose(rotation.as_matrix(), tcp[:3, :3], atol=4e-8)
        assert best["object_id"] == packet["ObjectID"]
    return {"frame": row["frame"], "obstacle_points": len(xyz), "clear": clear, "rejected": rejected,
            "status": packet["Status"], "object_id": packet["ObjectID"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    args = p.parse_args()
    exe = args.build.resolve() / "run_vision_pipeline.exe"
    args.reports.mkdir(exist_ok=True, parents=True)
    rows = capture(exe, args.reports, "json")
    with tempfile.TemporaryDirectory() as tmp:
        ascii_row = capture(exe, Path(tmp), "ascii", rows[0]["frame"])[0]
        installation = verify_calibrated_base(exe, Path(tmp), rows[0])
    assert ascii_row["ascii"] == rows[0]["ascii"]
    scene = Path("datasets/raw/tless_phase1/test_primesense/000014")
    cameras = json.loads((scene / "scene_camera.json").read_text())
    tool = yaml.safe_load(Path("config/pipeline_config.yaml").read_text())["grasp"]
    counts = [audit(r, cameras[str(r["frame"])], scene / "depth" / f"{r['frame']:06d}.png", tool) for r in rows]
    assert any(c["clear"] and c["rejected"] for c in counts)
    evidence = {"frames": counts, "json_loopback_frames": len(rows), "ascii_loopback_frames": 1,
                "all_candidate_counts_and_clearances_match_full_image": True, "calibrated_base": installation}
    print(json.dumps(evidence, indent=2))
    (args.reports / "acceptance.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
