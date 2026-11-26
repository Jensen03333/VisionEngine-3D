"""Measure the frozen 113-frame test split in independent C++ ORT processes."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import winreg

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"python_lab/export_onnx"))
sys.path.insert(0, str(ROOT/"python_lab/dataset_tools"))
from measure_phase4 import monitor
from prepare_phase3 import verify_prepared


def host_info(build):
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    compiler_files = list((build / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake"))
    compiler = max(compiler_files, key=lambda path: path.stat().st_mtime).read_text(encoding="utf-8")
    return {"system": platform.system(), "arch": platform.machine(), "cpu": cpu,
            "visible_ram_gib": psutil.virtual_memory().total / 2**30,
            "compiler": re.search(r'set\(CMAKE_CXX_COMPILER_ID "([^"]+)"', compiler)[1],
            "compiler_version": re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "([^"]+)"', compiler)[1],
            "build_type": re.search(r"(?m)^CMAKE_BUILD_TYPE:STRING=(.+)$", cache)[1],
            "generator": re.search(r"(?m)^CMAKE_GENERATOR:INTERNAL=(.+)$", cache)[1]}


def measure(build, reports):
    listing = ROOT/"datasets/generated/phase3/test.txt"
    image_names = listing.read_text().splitlines()
    if len(image_names)!=113:
        raise ValueError("Expected all 113 held-out images")
    # Check decoded sources against the release test split prior to measuring.
    verify_prepared(listing.parent, ["test"])
    stats = {"warmup": 6, "images": len(image_names), "image_list_sha256": hashlib.sha256(listing.read_bytes()).hexdigest(),
             "host": host_info(build), "backends": {}}
    reports.mkdir(exist_ok=True,parents=True)
    for backend in ("cpu","cuda-fp32","cuda-fp16","cuda-fp16-checked"):
        output = reports/f"{backend}-frames.jsonl"
        command = [str(build/"run_seg_benchmark.exe"),str(ROOT/"models/phase3_model.json"),backend,
                   str(listing),str(output),"6"]
        memory = monitor(command,reports/f"{backend}.log",reports/f"{backend}-memory.csv",backend)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        if [row["index"] for row in rows] != list(range(len(image_names))):
            raise ValueError("Missing per-image C++ samples")
        times = [row["total_ms"] for row in rows]
        if backend!="cpu" and not (0<memory["pid_local_peak_bytes"]<800_000_000):
            raise RuntimeError(f"GPU memory budget failed for {backend}")
        stats["backends"][backend] = dict(mean_ms=np.mean(times),p95_ms=np.percentile(times,95),
                                         p99_ms=np.percentile(times,99),fps=1000/np.mean(times),memory=memory)
        print(backend, stats["backends"][backend],flush=True)
    (reports/"summary.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path,required=True)
    p.add_argument("--reports",type=Path,required=True)
    a=p.parse_args()
    measure(a.build.resolve(),a.reports.resolve())
