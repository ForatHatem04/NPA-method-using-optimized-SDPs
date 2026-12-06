"""Device setup for splitting a batch over several CPU cores or GPUs.

On CPU, XLA's batched eigendecomposition runs the matrices one after another
(about 1 core busy). Exposing the CPU as N devices and splitting the batch over
them (BatchedADMM(..., devices=jax.devices())) runs N slices in parallel. The
same code splits a batch over several GPUs.

XLA reads the device count when JAX initialises, so call configure_cpu_devices
before the first `import jax` in the process.
"""
from __future__ import annotations

import os
import sys

FLAG = "--xla_force_host_platform_device_count"


def configure_cpu_devices(n: int | str = "auto") -> int:
    """Expose the host CPU as n JAX devices (default: usable cores). Returns n."""
    if n == "auto":
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    n = int(n)
    if "jax" in sys.modules:
        import jax
        have = len(jax.devices("cpu"))
        if have != n:
            raise RuntimeError(f"JAX already initialised with {have} CPU device(s); "
                               f"call configure_cpu_devices before importing jax")
        return n
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split() if not f.startswith(FLAG)]
    os.environ["XLA_FLAGS"] = " ".join(flags + [f"{FLAG}={n}"])
    return n


def batch_devices(spec: str | int | None = None):
    """Devices to split the batch over: None/'1' = single device, 'all' = every
    local device of the default backend, or an integer count."""
    import jax
    if spec in (None, "1", 1):
        return None
    devs = jax.local_devices()
    return devs if spec == "all" else devs[: int(spec)]
