"""Read registered Windows environments without activating or modifying them."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from importlib import metadata


PACKAGES = {
    "torch", "torchvision", "opencv-python", "opencv-python-headless",
    "opencv-contrib-python", "open3d", "onnx", "onnxruntime", "onnxruntime-gpu",
    "ultralytics",
}
# Header and link evidence are reported independently. Eigen is header-only.
SDKS = {
    "Eigen3": (["eigen3/Eigen/Core", "Eigen/Core"], []),
    "OpenCV": (["opencv2/core.hpp", "opencv4/opencv2/core.hpp"], ["opencv_core*.lib", "opencv_world*.lib"]),
    "PCL": (["pcl-*/pcl/pcl_base.h", "pcl/pcl_base.h"], ["pcl_common*.lib"]),
    "Open3D": (["open3d/Open3D.h"], ["Open3D.lib"]),
    "ONNXRuntime": (["onnxruntime_cxx_api.h", "onnxruntime/onnxruntime_cxx_api.h",
                    "onnxruntime/core/session/onnxruntime_cxx_api.h"], ["onnxruntime.lib"]),
    "yaml-cpp": (["yaml-cpp/yaml.h"], ["yaml-cpp*.lib"]),
    "GoogleTest": (["gtest/gtest.h"], ["gtest.lib", "gtest_main.lib"]),
}
RECORDS = {"python", "eigen", "libopencv", "opencv", "pcl", "open3d", "onnxruntime",
           "yaml-cpp", "gtest", "googletest", "cudatoolkit", "cuda-toolkit", "cuda-nvcc"}


def registered_prefixes():
    candidates = [Path(sys.prefix)]
    conda = shutil.which("conda.exe")
    if conda:
        proc = subprocess.run([conda, "env", "list", "--json"], capture_output=True, timeout=45)
        if proc.returncode == 0:
            candidates.extend(Path(p) for p in json.loads(proc.stdout)["envs"])
    registry = Path.home() / ".conda" / "environments.txt"
    if registry.is_file():
        candidates.extend(Path(p) for p in registry.read_text(encoding="utf-8-sig").splitlines() if p)
    return list(dict.fromkeys(p.resolve() for p in candidates if p.is_dir()))


def inventory(prefix):
    packages = {}
    site = prefix / "Lib" / "site-packages"
    if site.is_dir():
        for dist in metadata.distributions(path=[str(site)]):
            name = re.sub(r"[-_.]+", "-", dist.metadata.get("Name") or "").lower()
            if name in PACKAGES:
                packages[name] = dist.version
    records = {}
    for record in (prefix / "conda-meta").glob("*.json"):
        # Conda filenames are <name>-<version>-<build>. Filter before reading records.
        if record.stem.rsplit("-", 2)[0] in RECORDS:
            data = json.loads(record.read_text(encoding="utf-8"))
            records[data["name"]] = data["version"]
    print(f"env={prefix.name} conda={json.dumps(records, sort_keys=True)} "
          f"python_packages={json.dumps(packages, sort_keys=True)}")
    for relative in ("Library/bin/x86_64-w64-mingw32-g++.exe", "Library/mingw-w64/bin/g++.exe",
                     "Library/bin/clang++.exe", "Library/bin/nvcc.exe"):
        tool = prefix / relative
        if tool.is_file():
            result = subprocess.run([str(tool), "--version"], capture_output=True, text=True,
                                    errors="replace", timeout=15)
            print(f"  {tool.name}: {(result.stdout or result.stderr).splitlines()[0]}")
    return packages


def native_roots(prefixes):
    roots = [p / "Library" for p in prefixes]
    for key in ("CMAKE_PREFIX_PATH", "OpenCV_DIR", "Eigen3_DIR", "PCL_DIR", "Open3D_DIR",
                "ONNXRUNTIME_ROOT", "ONNXRUNTIME_DIR", "GTest_DIR", "yaml-cpp_DIR"):
        for entry in filter(None, os.environ.get(key, "").split(os.pathsep)):
            given = Path(entry)
            roots.extend([given, *list(given.parents)[:3]])
    if os.environ.get("VCPKG_INSTALLED_DIR"):
        roots.append(Path(os.environ["VCPKG_INSTALLED_DIR"]) / "x64-windows")
    if os.environ.get("VCPKG_ROOT"):
        roots.append(Path(os.environ["VCPKG_ROOT"]) / "installed" / "x64-windows")
    program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    roots.extend(program_files.glob("PCL*"))
    roots.extend(program_files.glob("Open3D*"))
    roots.extend([Path("C:/opencv/build"), program_files / "LLVM", Path("C:/local")])
    return list(dict.fromkeys(p for p in roots if p.is_dir()))


def inspect_sdks(roots):
    for name, (headers, libs) in SDKS.items():
        hits = []
        for root in roots:
            header = next((p for pat in headers for p in (root / "include").glob(pat)), None)
            if not header:
                continue
            lib_folders = [root / "lib", *root.glob("x64/vc*/lib")]
            lib = next((p for folder in lib_folders for pat in libs for p in folder.glob(pat)), None)
            link = str(lib) if lib else ("header-only" if not libs else "NOT FOUND in prefix")
            detail = f"header={header} link={link}"
            if name == "ONNXRuntime":
                api_header = header.with_name("onnxruntime_c_api.h")
                if api_header.is_file():
                    match = re.search(r"^#define ORT_API_VERSION (\d+)", api_header.read_text(encoding="utf-8"), re.M)
                    if match:
                        detail += f" C_API={match[1]}"
                dlls = sorted({p.name for folder in (root / "lib", root / "bin")
                               for p in folder.glob("onnxruntime*.dll")})
                detail += f" DLLs={dlls}"
            if name == "GoogleTest":
                version_file = root / "lib" / "cmake" / "GTest" / "GTestConfigVersion.cmake"
                if version_file.is_file():
                    match = re.search(r'set\(PACKAGE_VERSION "([^"]+)"\)', version_file.read_text(encoding="utf-8"))
                    if match:
                        detail += f" cmake_version={match[1]}"
            hits.append(detail)
        print(f"native {name}: " + (" | ".join(hits) if hits else "NOT FOUND in inspected prefixes"))


def runtime_probe(label, interpreter, code):
    if interpreter is None:
        print(f"{label}: UNTESTED (no candidate environment)")
        return
    proc = subprocess.run([str(interpreter), "-B", "-c", code], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=90)
    print(f"{label}: env={interpreter.parent.name} exit={proc.returncode}")
    print((proc.stdout + proc.stderr).strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--sdk-prefix", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(f"inventory_python={sys.version.split()[0]} interpreter={sys.executable}")
    prefixes = registered_prefixes()
    gpu_python, ort_python, cv_python = args.gpu_python, None, None
    for prefix in prefixes:
        packages = inventory(prefix)
        exe = prefix / "python.exe"
        if not exe.is_file():
            continue
        torch_gpu = prefix / "Lib" / "site-packages" / "torch" / "lib" / "torch_cuda.dll"
        if gpu_python is None and torch_gpu.is_file():
            gpu_python = exe
        if ort_python is None and any(p.startswith("onnxruntime") for p in packages):
            ort_python = exe
        if cv_python is None and any(p.startswith("opencv-") for p in packages):
            cv_python = exe
    inspect_sdks(list(dict.fromkeys(native_roots(prefixes) + args.sdk_prefix)))
    for folder in (Path("C:/Program Files/LLVM/bin"), Path("C:/msys64/ucrt64/bin"),
                   Path("C:/msys64/mingw64/bin")):
        for name in ("clang++.exe", "g++.exe"):
            if (folder / name).is_file():
                print(f"additional compiler: {folder / name}")
    runtime_probe("torch CUDA", gpu_python, """
import torch
print('torch', torch.__version__, 'CUDA runtime', torch.version.cuda, 'cuDNN', torch.backends.cudnn.version())
print('CUDA available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0), 'compute capability', torch.cuda.get_device_capability(0))
    print('device tensor 1+1 =', (torch.ones(1, device='cuda') + 1).item())
""")
    runtime_probe("ORT Python", ort_python,
                  "import onnxruntime as o; print(o.__version__, o.get_available_providers())")
    runtime_probe("OpenCV Python", cv_python, "import cv2; print(cv2.__version__)")


if __name__ == "__main__":
    main()
