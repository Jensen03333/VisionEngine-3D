"""Sample native deployment only: WDDM local memory of the target PID and NVML whole-card memory."""

import csv
import ctypes as ct
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import pynvml as nv


class OpenAdapter(ct.Structure):
    _fields_ = [("luid", ct.c_ubyte * 8), ("adapter", ct.c_uint32)]


class VideoMemory(ct.Structure):
    _fields_ = [
        ("process", ct.c_void_p),
        ("adapter", ct.c_uint32),
        ("group", ct.c_uint32),
        ("budget", ct.c_uint64),
        ("usage", ct.c_uint64),
        ("reservation", ct.c_uint64),
        ("available", ct.c_uint64),
        ("physical_index", ct.c_uint32),
    ]


class RawCounter(ct.Structure):
    _fields_ = [
        ("status", ct.c_uint32),
        ("filetime", ct.c_uint32 * 2),
        ("first", ct.c_int64),
        ("second", ct.c_int64),
        ("count", ct.c_uint32),
    ]


class CounterItem(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("raw", RawCounter)]


def check(status, name):
    if status:
        raise OSError(f"{name} failed (0x{status & 0xffffffff:08x})")


class WddmSampler:
    def __init__(self):
        self.gdi = ct.WinDLL("gdi32")
        driver = ct.WinDLL("nvcuda")
        check(driver.cuInit(0), "cuInit")
        self.open = OpenAdapter()
        node = ct.c_uint()
        check(driver.cuDeviceGetLuid(self.open.luid, ct.byref(node), 0), "cuDeviceGetLuid")
        check(self.gdi.D3DKMTOpenAdapterFromLuid(ct.byref(self.open)), "OpenAdapterFromLuid")
        self.pdh = ct.WinDLL("pdh")
        self.query, self.counter = ct.c_void_p(), ct.c_void_p()
        check(self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)), "PdhOpenQuery")
        check(
            self.pdh.PdhAddEnglishCounterW(
                self.query, r"\GPU Process Memory(*)\Dedicated Usage", 0, ct.byref(self.counter)
            ),
            "PdhAddEnglishCounter",
        )
        luid = int.from_bytes(bytes(self.open.luid), "little")
        self.suffix = f"_luid_0x{luid>>32:08x}_0x{luid & 0xffffffff:08x}_phys_0"

    def dedicated_bytes(self, pid):
        check(self.pdh.PdhCollectQueryData(self.query), "PdhCollectQueryData")
        size, count = ct.c_uint32(), ct.c_uint32()
        status = (
            self.pdh.PdhGetRawCounterArrayW(self.counter, ct.byref(size), ct.byref(count), None) & 0xFFFFFFFF
        )
        if status != 0x800007D2:  # PDH_MORE_DATA reports the required buffer size.
            check(status, "PdhGetRawCounterArray size")
        buf = ct.create_string_buffer(size.value)
        check(
            self.pdh.PdhGetRawCounterArrayW(self.counter, ct.byref(size), ct.byref(count), buf),
            "PdhGetRawCounterArray",
        )
        target = f"pid_{pid}" + self.suffix
        for item in ct.cast(buf, ct.POINTER(CounterItem))[: count.value]:
            if item.name.lower() == target:
                if item.raw.status not in (0, 1):
                    raise OSError(f"Invalid dedicated memory counter for PID {pid}")
                return item.raw.first
        return 0  # The GPU scheduler has no instance for this PID on the selected adapter.

    def local_bytes(self, process):
        info = VideoMemory(int(process._handle), self.open.adapter, 0)
        status = self.gdi.D3DKMTQueryVideoMemoryInfo(ct.byref(info)) & 0xFFFFFFFF
        if status in (0xC000000D, 0xC000010A):  # Not registered yet, or the process is terminating.
            return None
        if status == 0xC00002B6:  # A process can destroy its last device as the monitor enters the syscall.
            try:
                if process.wait(timeout=0.5) == 0:
                    return None
            except subprocess.TimeoutExpired:
                pass
        check(status, "QueryVideoMemoryInfo")
        return info.usage

    def close(self):
        check(self.pdh.PdhCloseQuery(self.query), "PdhCloseQuery")
        handle = ct.c_uint(self.open.adapter)
        check(self.gdi.D3DKMTCloseAdapter(ct.byref(handle)), "CloseAdapter")


def monitor(command, log, csv_path, backend):
    nv.nvmlInit()
    sampler = WddmSampler()
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        baseline = nv.nvmlDeviceGetMemoryInfo(gpu).used
        board = nv.nvmlDeviceGetName(gpu)
        driver = nv.nvmlSystemGetDriverVersion()
        if nv.nvmlDeviceGetMemoryInfo(gpu).free < 900_000_000 and backend != "cpu":
            raise RuntimeError("Insufficient free board memory for the CUDA deployment test")
        rows = []
        with Path(log).open("w", encoding="utf8") as out, Path(csv_path).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "elapsed_ms",
                    "pid",
                    "pid_wddm_budget_usage_bytes",
                    "board_used_bytes",
                    "ram_available_bytes",
                    "pid_dedicated_bytes",
                ]
            )
            start = time.perf_counter()
            with subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT) as child:
                try:
                    while child.poll() is None:
                        usage = sampler.local_bytes(child)
                        dedicated = sampler.dedicated_bytes(child.pid)
                        used = nv.nvmlDeviceGetMemoryInfo(gpu).used
                        row = [
                            (time.perf_counter() - start) * 1000,
                            child.pid,
                            usage,
                            used,
                            psutil.virtual_memory().available,
                            dedicated,
                        ]
                        writer.writerow(row)
                        rows.append(row)
                        if backend.startswith("cuda-fp16") and max(usage or 0, dedicated) >= 800_000_000:
                            raise MemoryError(
                                f"FP16 per-process GPU usage reached {max(usage or 0,dedicated)} bytes"
                            )
                        time.sleep(0.01)
                finally:
                    if child.poll() is None:
                        child.kill()
                if child.wait():
                    raise RuntimeError(f"Benchmark failed, see {log}")
        budget_peak = max((r[2] or 0 for r in rows), default=0)
        dedicated_peak = max((r[5] for r in rows), default=0)
        if not rows or (backend != "cpu" and min(budget_peak, dedicated_peak) == 0):
            raise RuntimeError("Missing per-process GPU samples")
        return dict(
            gpu=board,
            driver=driver,
            interval_target_ms=10,
            sample_count=len(rows),
            max_sample_gap_ms=float(np.diff([r[0] for r in rows]).max()) if len(rows) > 1 else 0,
            pid_local_peak_bytes=max(budget_peak, dedicated_peak),
            pid_budget_peak_bytes=budget_peak,
            pid_dedicated_peak_bytes=dedicated_peak,
            registered_samples=sum(r[2] is not None for r in rows),
            board_baseline_bytes=baseline,
            board_peak_bytes=max(r[3] for r in rows),
            min_free_ram_bytes=min(r[4] for r in rows),
        )
    finally:
        sampler.close()
        nv.nvmlShutdown()
