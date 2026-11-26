"""Fine-tune YOLO11s-seg on one RTX 3050 with AMP and a whole-device memory budget."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from fetch_phase3 import atomic_bytes, digest, fetch_range
from prepare_phase3 import verify_prepared

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_VERBOSE"] = "false"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/phase3-ultralytics"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import psutil
import pynvml as nv
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationTrainer

BUDGET = 3_200_000_000
WEIGHTS = {
    "yolo11s-seg.pt": (20669228, "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3"),
    "yolo11n.pt": (5613764, "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
}
WEIGHT_REVISION = "8b8ac7d1fae7468f85dbf89670dd66f41f485aab"


def ensure_weights(folder):
    import hashlib
    for name, (size, expected) in WEIGHTS.items():
        path = folder / name
        if path.is_file() and digest(path) == expected:
            continue
        url = f"https://huggingface.co/Ultralytics/YOLO11/resolve/{WEIGHT_REVISION}/{name}"
        chunk = 1024 * 1024
        def download(start):
            return fetch_range(url, start, min(start + chunk, size), size)
        with ThreadPoolExecutor(max_workers=6) as pool:
            data = b"".join(pool.map(download, range(0, size, chunk)))
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected upstream checkpoint: {name}")
        atomic_bytes(path, data)


class MaskTrainer(SegmentationTrainer):
    def get_dataloader(self, dataset_path, batch_size=2, rank=0, mode="train"):
        # Upstream doubles validation batch size. Keep validation under the same budget.
        return super().get_dataloader(dataset_path, min(batch_size, self.args.batch), rank, mode)

    def validate(self):
        metrics = self.validator(self)
        metrics.pop("fitness")
        quality = float(metrics["metrics/mAP50-95(M)"])
        if not math.isfinite(quality):
            raise ValueError("Non-finite validation mask AP")
        if self.best_fitness is None or quality >= self.best_fitness:
            self.best_fitness = quality
        return metrics, quality


class MemoryTrace:
    def __init__(self, folder):
        self.folder = folder
        self.stop = threading.Event()
        self.peak, self.samples, self.error = 0, 0, None
        self.min_available = psutil.virtual_memory().available
        self.max_rss = 0

    def __enter__(self):
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByIndex(0)
        mem = nv.nvmlDeviceGetMemoryInfo(self.handle)
        self.initial, self.capacity = mem.used, mem.total
        self.start = time.perf_counter()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        try:
            proc = psutil.Process()
            with (self.folder / "memory.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["seconds", "device_used_bytes", "host_available_bytes", "process_rss_bytes"])
                while True:
                    used = nv.nvmlDeviceGetMemoryInfo(self.handle).used
                    avail, rss = psutil.virtual_memory().available, proc.memory_info().rss
                    self.peak = max(self.peak, used)
                    self.min_available = min(self.min_available, avail)
                    self.max_rss = max(self.max_rss, rss)
                    self.samples += 1
                    writer.writerow([round(time.perf_counter()-self.start, 3), used, avail, rss])
                    if self.stop.wait(.1):
                        break
        except Exception as exc:
            self.error = exc

    def check(self, _=None):
        if self.error:
            raise RuntimeError("Lost GPU memory telemetry") from self.error
        if self.peak >= BUDGET:
            raise MemoryError(f"Whole-device VRAM reached {self.peak} bytes")

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        nv.nvmlShutdown()
        snapshot = dict(budget_bytes=BUDGET, nvml_baseline_bytes=self.initial,
                        device_capacity_bytes=self.capacity, nvml_peak_bytes=self.peak,
                        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(), samples=self.samples,
                        sample_interval_s=.1, host_min_available_bytes=self.min_available,
                        host_process_peak_rss_bytes=self.max_rss, elapsed_s=time.perf_counter()-self.start)
        (self.folder/"resources.json").write_text(json.dumps(snapshot, indent=2), encoding="utf8")
        print("Resources", json.dumps(snapshot), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets/generated/phase3/data.yaml")
    p.add_argument("--weights-dir", type=Path, default=ROOT / "datasets/cache/phase3")
    p.add_argument("--runs", type=Path, default=ROOT / "build/phase3-training")
    p.add_argument("--reports", type=Path, default=ROOT / "reports/phase3")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=512)
    args = p.parse_args()
    if not (1 <= args.batch <= 8 and 64 <= args.imgsz <= 640 and args.imgsz % 32 == 0 and args.epochs > 0):
        p.error("Require batch 1..8, imgsz 64..640 divisible by 32, and positive epochs")
    if os.environ["CUDA_VISIBLE_DEVICES"] != "0" or not torch.cuda.is_available():
        raise RuntimeError("Phase 3 requires physical CUDA device 0 for paired NVML telemetry")
    data, weights, runs, reports = (x.resolve() for x in (args.data, args.weights_dir, args.runs, args.reports))
    if not data.is_file():
        raise FileNotFoundError(data)
    if data.name != "data.yaml":
        raise ValueError("Expected the prepared Phase 3 data.yaml")
    split_hash = verify_prepared(data.parent, ("train", "val"))
    ensure_weights(weights)
    reports.mkdir(parents=True, exist_ok=True)
    original_dir = Path.cwd()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with MemoryTrace(reports) as trace:
        # Leave headroom for CUDA/cuDNN and desktop allocations outside the caching allocator.
        allowance = min(1_440_000_000, BUDGET - trace.initial - 500_000_000)
        if allowance <= 0:
            raise MemoryError("Insufficient free VRAM at startup")
        torch.cuda.set_per_process_memory_fraction(allowance / trace.capacity)
        torch.cuda.reset_peak_memory_stats()
        try:
            # The library's own AMP equivalence probe looks up yolo11n.pt in the current directory.
            os.chdir(weights)
            model = YOLO(str(weights / "yolo11s-seg.pt"))
            best_epoch = 0
            def check_amp(trainer):
                if not trainer.amp or not trainer.scaler.is_enabled():
                    raise RuntimeError("CUDA AMP and gradient scaling must both be active")
                print(f"CUDA AMP={trainer.amp} scaler={trainer.scaler.is_enabled()} "
                      f"allocator_limit={allowance} device={torch.cuda.get_device_name()}", flush=True)
                trace.check()

            def log_epoch(trainer):
                nonlocal best_epoch
                val = trainer.metrics["metrics/mAP50-95(M)"]
                losses = trainer.tloss.detach().cpu().tolist()
                if not all(math.isfinite(x) for x in losses):
                    raise ValueError("Non-finite segmentation training loss")
                if val == trainer.best_fitness:
                    best_epoch = trainer.epoch + 1
                print(f"epoch={trainer.epoch+1} val_mask_AP={val:.6f} losses={losses} "
                      f"peak_device_MB={trace.peak/1e6:.1f}", flush=True)
                trace.check()

            model.add_callback("on_train_start", check_amp)
            model.add_callback("on_train_batch_end", trace.check)
            model.add_callback("on_val_batch_end", trace.check)
            model.add_callback("on_model_save", log_epoch)
            model.train(trainer=MaskTrainer, data=str(data), project=str(runs), name="fit", exist_ok=False,
                        epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=0, amp=True,
                        workers=0, cache=False, seed=1729, deterministic=True, freeze=10, nbs=8,
                        optimizer="AdamW", lr0=.001, lrf=.08, cos_lr=True, warmup_epochs=1,
                        warmup_bias_lr=.005, patience=12, mosaic=.25, close_mosaic=5,
                        translate=.09, scale=.25, degrees=12, overlap_mask=False, mask_ratio=2,
                        max_det=100, plots=False, save=True, verbose=False)
            trace.check()
            trainer = model.trainer
            save_dir = trainer.save_dir
            shutil.copyfile(save_dir/"results.csv", reports/"epochs.csv")
            shutil.copyfile(save_dir/"args.yaml", reports/"train_args.yaml")
            summary = dict(model="YOLO11s-seg", upstream_sha256=WEIGHTS["yolo11s-seg.pt"][1],
                           amp=bool(trainer.amp), scaler=trainer.scaler.is_enabled(), best_epoch=best_epoch,
                           epochs=trainer.epoch+1, best_val_mask_ap=trainer.best_fitness,
                           imgsz=args.imgsz, batch=args.batch, allocator_limit_bytes=allowance,
                           best_checkpoint=os.path.relpath(trainer.best, reports).replace(os.sep, "/"),
                           checkpoint_sha256=digest(trainer.best), split_sha256=split_hash, gpu=torch.cuda.get_device_name(),
                           python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                           cudnn=torch.backends.cudnn.version(),
                           versions={n: version(n) for n in ("ultralytics", "torchvision", "pycocotools",
                                    "onnx", "onnxruntime", "nvidia-ml-py")})
        finally:
            os.chdir(original_dir)
    trace.check()
    atomic_bytes(reports/"training.json", json.dumps(summary, indent=2).encode())
    print("Training", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
