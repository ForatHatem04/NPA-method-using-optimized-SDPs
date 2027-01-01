"""Native kernels, compiled on first use with the system C compiler.

``library()`` returns the loaded library or None (no compiler, or BATCHNPA_NO_NATIVE set), and
callers fall back to NumPy. The build is cached per source, flags and machine in
$BATCHNPA_CACHE (default ~/.cache/batchnpa).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

SOURCES = [Path(__file__).with_name(f) for f in ("ipm.c", "seesaw.c", "flow.c", "certify.c", "dual_predict.c")]
HEADERS = [Path(__file__).with_name(f) for f in ("ipm_kernel.h", "ipm_nt.h")]
COMMON = ["-O3", "-ffp-contract=fast", "-fno-math-errno", "-shared", "-fPIC"]
TUNING = (["-mcpu=native"], ["-march=native"], [])           # first one the compiler accepts


def _build() -> Path | None:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc or not all(f.exists() for f in SOURCES + HEADERS):
        return None
    key = hashlib.sha256("|".join([*(f.read_text() for f in SOURCES + HEADERS), cc, *COMMON, platform.machine(),
                                   platform.processor(), platform.node()]).encode()).hexdigest()[:20]
    cache = Path(os.environ.get("BATCHNPA_CACHE", Path.home() / ".cache" / "batchnpa"))
    out = cache / f"native-{key}.so"
    if out.exists():
        return out
    try:
        cache.mkdir(parents=True, exist_ok=True)
        for tune in TUNING:
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
            os.close(fd)
            r = subprocess.run([cc, *COMMON, *tune, "-o", tmp, *map(str, SOURCES), "-lm", "-lpthread"],
                               capture_output=True, timeout=120)
            if r.returncode == 0:
                os.replace(tmp, out)                          # atomic: safe with parallel builds
                return out
            os.unlink(tmp)
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _lapack(name: str):
    """Address of a LAPACK routine from SciPy (Cholesky of large Schur matrices), or None."""
    try:
        from scipy.linalg import cython_lapack
        cap = cython_lapack.__pyx_capi__[name]
        tag = ctypes.pythonapi.PyCapsule_GetName
        tag.restype, tag.argtypes = ctypes.c_char_p, [ctypes.py_object]
        ptr = ctypes.pythonapi.PyCapsule_GetPointer
        ptr.restype, ptr.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
        return ptr(cap, tag(cap))
    except Exception:  # noqa: BLE001 - optional fast path
        return None


@lru_cache(maxsize=1)
def library():
    if os.environ.get("BATCHNPA_NO_NATIVE"):
        return None
    path = _build()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:
        return None
    lib.npa_ipm_batch.restype = ctypes.c_int
    lib.npa_seesaw.restype = lib.npa_flow_3322.restype = lib.npa_certify.restype = lib.npa_dual_predict.restype = ctypes.c_int
    for name in ("dpotrf", "spotrf", "dsyevd", "ssyevd"):
        setattr(lib, name, _lapack(name))
    return lib


def available() -> bool:
    return library() is not None
