"""Run native benchmarks, check kernel placement, then compare all frames of the frozen test split."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from measure_phase4 import monitor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from fetch_phase3 import digest
from prepare_phase3 import read_json, save_json, verify_prepared

BACKENDS = ("cpu", "cuda-fp32", "cuda-fp16", "cuda-fp16-checked")


def execute(command, log):
    with log.open("w", encoding="utf8") as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(
            f"{command[0]} exited with {proc.returncode}\n{log.read_text(encoding='utf8',errors='replace')[-2500:]}"
        )


def summarize(rows):
    stages = {}
    durations = np.array([[r["pre_ms"], r["forward_ms"], r["decode_ms"]] for r in rows])
    for name, times in zip(
        ("preprocess", "forward", "decode", "total"), [*durations.T, np.array([r["total_ms"] for r in rows])]
    ):
        stages[name] = dict(
            mean_ms=float(times.mean()),
            p95_ms=float(np.percentile(times, 95)),
            p99_ms=float(np.percentile(times, 99)),
        )
    return stages, 1000 / stages["total"]["mean_ms"]


def placement(cmd, temp, reports, backend):
    execute([*cmd, "--profile", temp / "profile"], reports / f"{backend}-profile.log")
    paths = list(temp.glob("profile*.json"))
    if len(paths) != (2 if backend == "cuda-fp16-checked" else 1):
        raise ValueError("Unexpected number of ORT session profiles")
    counters = Counter()
    for path in paths:
        events = read_json(path)
        per_session = Counter()
        for event in events:
            data = event.get("args", {})
            if event.get("cat") == "Node" and data.get("provider"):
                per_session[data["provider"], data["op_name"]] += 1
        if not any("Conv" in op for ep, op in per_session):
            raise ValueError("No convolution in the native session profile")
        counters.update(per_session)
        suffix = "-review" if path.name.startswith("profile-fp32") else ""
        with path.open("rb") as f, gzip.open(
            reports / f"{backend}{suffix}-ort-profile.json.gz", "wb"
        ) as compressed:
            shutil.copyfileobj(f, compressed)
    wanted = "CPUExecutionProvider" if backend == "cpu" else "CUDAExecutionProvider"
    if not any(ep == wanted and "Conv" in op for ep, op in counters):
        raise RuntimeError(f"No actual convolution ran on {wanted}")
    if backend != "cpu" and any(
        ep != "CUDAExecutionProvider" and op in ("Conv", "FusedConv", "ConvTranspose", "MatMul", "Gemm")
        for ep, op in counters
    ):
        raise RuntimeError("A CUDA convolution or matrix multiplication fell back to CPU")
    return {
        ep: {op: n for (provider, op), n in sorted(counters.items()) if provider == ep}
        for ep in sorted({key[0] for key in counters})
    }


def verify_wrong_precision(exe, manifest, image, build, reports):
    with TemporaryDirectory(dir=build, prefix="dtype-check-") as folder:
        temp = Path(folder)
        release = read_json(manifest)
        # Supply the authentic size and digest so that the scalar-type check is actually reached.
        half = release["graphs"]["fp16"].copy()
        half["file"] = str((manifest.parent / half["file"]).resolve())
        release["graphs"]["fp32"] = half
        wrong = temp / "manifest.json"
        save_json(wrong, release)
        listing = temp / "one.txt"
        listing.write_text(str(image.resolve()), encoding="utf8")
        output = temp / "frames.jsonl"
        proc = subprocess.run([exe, wrong, "cpu", listing, output, "0"], capture_output=True, text=True)
        if proc.returncode == 0 or "Incompatible graph tensor: images" not in proc.stderr or output.exists():
            raise ValueError("An FP16 graph advertised as FP32 escaped input-contract validation")
        (reports / "wrong-precision.log").write_text(
            f"exit={proc.returncode}\n{proc.stderr}", encoding="utf8"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=ROOT / "datasets/generated/phase3")
    p.add_argument("--manifest", type=Path, default=ROOT / "models/phase3_model.json")
    args = p.parse_args()
    build, reports, assets = args.build.resolve(), args.reports.resolve(), args.assets.resolve()
    exe = build / "run_seg_benchmark.exe"
    reports.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    verify_prepared(args.dataset, ["val", "test"])
    release = read_json(args.manifest)
    hashes = {name: digest(args.manifest.parent / g["file"]) for name, g in release["graphs"].items()}
    if any(hashes[k] != g["sha256"] for k, g in release["graphs"].items()) or (
        digest(args.manifest.parent / release["checkpoint"]) != release["checkpoint_sha256"]
    ):
        raise ValueError("Release SHA-256 mismatch")
    paths = [args.dataset / s for s in (args.dataset / "test.txt").read_text().splitlines()]
    verify_wrong_precision(exe, args.manifest, paths[0], build, reports)
    execute(
        [
            sys.executable,
            "-s",
            Path(__file__).with_name("calibrate_phase4.py"),
            "--build",
            build,
            "--dataset",
            args.dataset,
            "--manifest",
            args.manifest,
            "--reports",
            reports,
        ],
        reports / "calibration.log",
    )
    summary = dict(
        frames=len(paths),
        warmup=6,
        model_sha256=hashes,
        checkpoint_sha256=release["checkpoint_sha256"],
        image_list_sha256=digest(args.dataset / "test.txt"),
        backends={},
    )
    gates = {}
    for backend in BACKENDS:
        with TemporaryDirectory(dir=build, prefix=f"verify-{backend}-") as work:
            temp = Path(work)
            one = temp / "one.txt"
            one.write_text(str(paths[0].resolve()) + "\n", encoding="utf8")
            base = [exe, args.manifest, backend]
            samples = reports / f"{backend}-frames.jsonl"
            cmd = [*base, args.dataset / "test.txt", samples, str(summary["warmup"])]
            memory = monitor(
                cmd, reports / f"{backend}-benchmark.log", reports / f"{backend}-memory.csv", backend
            )
            rows = [json.loads(s) for s in samples.read_text().splitlines()]
            if [r["index"] for r in rows] != list(range(len(paths))):
                raise ValueError("Incomplete native measurement")
            times, fps = summarize(rows)
            checked = backend == "cuda-fp16-checked"
            if checked:
                reviewed = [r["index"] for r in rows if r["fp32_reviewed"]]
                if not reviewed or len(reviewed) == len(rows):
                    raise ValueError("Expected to exercise both precision paths")
                one.write_text(str(paths[reviewed[0]].resolve()) + "\n", encoding="utf8")
            nodes = placement([*base, one, temp / "prof.jsonl", "0"], temp, reports, backend)
            summary["backends"][backend] = dict(
                timing=times,
                fps=fps,
                memory=memory,
                nodes=nodes,
                fp32_reviewed_frames=sum(r["fp32_reviewed"] for r in rows),
            )
            save_json(reports / "benchmark.json", summary)
            print(
                f"{backend}: {len(rows)} frames, {fps:.2f} FPS, PID VRAM {memory['pid_local_peak_bytes']/1e6:.2f} MB",
                flush=True,
            )
            dump, captured = temp / "raw", temp / "native.jsonl"
            execute(
                [*base, args.dataset / "test.txt", captured, "0", "--dump", dump],
                reports / f"{backend}-capture.log",
            )
            captured_rows = [json.loads(s) for s in captured.read_text().splitlines()]
            if [(r["instances"], r["fp32_reviewed"]) for r in rows] != [
                (r["instances"], r["fp32_reviewed"]) for r in captured_rows
            ]:
                raise ValueError("Detections changed between benchmark and capture")
            align = [
                sys.executable,
                "-s",
                Path(__file__).with_name("align_phase4.py"),
                "--backend",
                backend,
                "--dataset",
                args.dataset,
                "--manifest",
                args.manifest,
                "--reports",
                reports,
                "--dump",
                dump,
                "--rows",
                captured,
            ]
            if backend == "cuda-fp16":
                execute([*align, "--write-torch-fp16"], reports / "torch-cuda-fp16.log")
            execute(align, reports / f"{backend}-alignment.log")
            if checked:
                execute(
                    [*base, args.dataset / "val.txt", captured, "0", "--dump", dump],
                    reports / "checked-validation-capture.log",
                )
                execute([*align, "--split", "val"], reports / "checked-validation.log")
                gates[backend] = {split: read_json(reports / f"checked-{split}.json")["strict_gate_passed"]
                                  for split in ("val", "test")}
                continue
            result = read_json(reports / f"{backend}-alignment.json")
            gates[backend] = {key: result[key] for key in
                              ("native_parity_passed", "same_precision_gate_passed", "original_fp32_gate_passed")}
            print(
                f"{backend}: torch/C++ mean Mask IoU {result['pairs']['torch_cpp']['mean_iou']:.8f}",
                flush=True,
            )
    execute(
        [
            sys.executable,
            "-s",
            Path(__file__).with_name("phase4_cloud.py"),
            "--build",
            build,
            "--reports",
            reports,
            "--assets",
            assets,
            "--manifest",
            args.manifest,
        ],
        reports / "cloud.log",
    )
    failed = [f"{backend}/{k}" for backend, items in gates.items() for k, v in items.items() if not v]
    save_json(reports / "acceptance.json", dict(mask_iou_threshold=0.995, required_fraction_over_threshold=0.995,
                                               unmatched_iou=0, backends=gates, failed=failed, passed=not failed))
    print("Completed all backend measurements, RGB-D cloud verification and render.", flush=True)
    if failed:
        raise SystemExit("Phase 4 strict accuracy gate FAILED: " + ", ".join(failed))
    print("Phase 4 strict accuracy gate PASSED.", flush=True)


if __name__ == "__main__":
    main()
