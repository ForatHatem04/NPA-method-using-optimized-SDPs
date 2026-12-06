"""Device setup for splitting a batch over CPU cores or GPUs."""

from .devices import batch_devices, configure_cpu_devices

__all__ = ["configure_cpu_devices", "batch_devices"]
