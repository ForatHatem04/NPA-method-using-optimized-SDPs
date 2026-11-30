"""GPU energy measurement via NVML (nvidia-ml-py).

Uses the hardware energy counter (Volta and newer: V100, T4, A100, H100, L4,
...). Where that is unavailable (e.g. P100), it falls back to sampling power
every ``interval`` seconds and integrating. Without NVML or a GPU, ``joules``
stays None.

    with GPUEnergy() as e:
        run()
    e.joules, e.method
"""
from __future__ import annotations

import threading
import time


class GPUEnergy:
    def __init__(self, index: int = 0, interval: float = 0.05):
        self.index, self.interval = index, interval
        self.joules = None
        self.method = None
        self._nv = self._h = None
        try:
            import pynvml as nv
            nv.nvmlInit()
            self._nv, self._h = nv, nv.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            return
        try:
            nv.nvmlDeviceGetTotalEnergyConsumption(self._h)
            self.method = "counter"
        except Exception:
            self.method = "power-sampling"

    def __enter__(self):
        if self._nv is None:
            return self
        self._t0 = time.perf_counter()
        if self.method == "counter":
            self._e0 = self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h)  # mJ
        else:
            self._acc, self._stop = 0.0, threading.Event()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        last = time.perf_counter()
        while not self._stop.wait(self.interval):
            now = time.perf_counter()
            self._acc += self._nv.nvmlDeviceGetPowerUsage(self._h) / 1000.0 * (now - last)  # mW -> W
            last = now

    def __exit__(self, *exc):
        if self._nv is None:
            return False
        if self.method == "counter":
            self.joules = (self._nv.nvmlDeviceGetTotalEnergyConsumption(self._h) - self._e0) / 1000.0
        else:
            self._stop.set()
            self._thread.join()
            self.joules = self._acc
        return False


def gpu_info(index: int = 0) -> dict | None:
    """Static GPU description from NVML, or None."""
    try:
        import pynvml as nv
        nv.nvmlInit()
        h = nv.nvmlDeviceGetHandleByIndex(index)
        name = nv.nvmlDeviceGetName(h)
        return {
            "name": name.decode() if isinstance(name, bytes) else name,
            "memory_gb": round(nv.nvmlDeviceGetMemoryInfo(h).total / 2**30, 1),
            "driver": (lambda d: d.decode() if isinstance(d, bytes) else d)(nv.nvmlSystemGetDriverVersion()),
            "power_limit_w": nv.nvmlDeviceGetPowerManagementLimit(h) / 1000.0,
            "count": nv.nvmlDeviceGetCount(),
        }
    except Exception:
        return None
