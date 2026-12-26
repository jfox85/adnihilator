"""Best-effort per-job memory readings, including Metal on macOS."""

import ctypes
import json
import os
import sys
import time
from contextlib import contextmanager, suppress
from itertools import count
from pathlib import Path
from typing import Iterator

_STARTED = time.monotonic()
_JOBS = count(1)


class _Usage(ctypes.Structure):
    # Darwin sys/resource.h, struct rusage_info_v0. Use the complete buffer.
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("proc_start_abstime", ctypes.c_uint64),
        ("proc_exit_abstime", ctypes.c_uint64),
    ]


def _process_memory() -> dict[str, int]:
    if sys.platform == "darwin":
        usage = _Usage()
        if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) == 0:
            return {"footprint": usage.phys_footprint, "rss": usage.resident_size}
    elif sys.platform.startswith("linux"):
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return {"rss": pages * os.sysconf("SC_PAGE_SIZE")}
    return {}


def _snapshot() -> dict[str, float]:
    readings = {}
    with suppress(Exception):
        readings.update(_process_memory())
    # Do not initialize MLX or allocate a GPU context just for telemetry.
    mlx = sys.modules.get("mlx.core")
    if mlx is not None:
        for key in ("active", "cache", "peak"):
            with suppress(Exception):
                readings[f"mlx_{key}"] = int(getattr(mlx, f"get_{key}_memory")())
    return {key: round(value / 2**20, 2) for key, value in readings.items()}


@contextmanager
def job_memory(kind: str, episode_id: str) -> Iterator[None]:
    """Record one JSON line per claimed job without changing its failure handling."""
    started = time.monotonic()
    with suppress(Exception):
        sys.modules["mlx.core"].reset_peak_memory()
    before = _snapshot()
    success = False
    try:
        yield
        success = True
    finally:
        with suppress(Exception):
            now = time.monotonic()
            record = {
                "timestamp": int(time.time()),
                "pid": os.getpid(),
                "job": next(_JOBS),
                "episode_id": episode_id,
                "kind": kind,
                "success": success,
                "worker_age_s": round(now - _STARTED, 1),
                "elapsed_s": round(now - started, 1),
                "before_mib": before,
                "after_mib": _snapshot(),
            }
            print("Job memory: " + json.dumps(record), flush=True)
