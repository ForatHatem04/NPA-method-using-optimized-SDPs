"""Append benchmark runs to a JSON-lines log (one record per line).

Each record has the same top-level shape, so the whole log can be loaded
with ``pandas.read_json(path, lines=True)`` and filtered by commit, hardware,
case or settings:

    {"run_id", "timestamp", "kind", "label", "git": {...}, "env": {...},
     "argv": [...], "settings": {...}, "results": {...} | [...]}

The log deliberately records no host name, user name or paths outside the repo.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import uuid
from pathlib import Path

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "docs" / "runs" / "runs.jsonl"
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "XLA_FLAGS", "CUDA_VISIBLE_DEVICES", "OMP_PROC_BIND", "OMP_PLACES")


def _git() -> dict:
    # Remote runs (Modal, a copied tree) have no .git: the launcher passes these.
    if os.environ.get("BATCHNPA_GIT_COMMIT"):
        return {"commit": os.environ["BATCHNPA_GIT_COMMIT"],
                "branch": os.environ.get("BATCHNPA_GIT_BRANCH", ""),
                "dirty": os.environ.get("BATCHNPA_GIT_DIRTY", "0") == "1"}
    root = Path(__file__).resolve().parents[2]
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "--short", "HEAD"),
            "branch": run("branch", "--show-current"),
            # dirty = uncommitted changes to code (edits under docs/ or results/ don't count)
            "dirty": any(not l[3:].startswith(("docs/", "results/"))
                         for l in run("status", "--porcelain", "--untracked-files=no").splitlines())}


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "jax", "jaxlib", "cvxpy", "mosek", "clarabel", "scs", "mpi4py"):
        m = sys.modules.get(mod)
        if m is None:
            continue
        v = getattr(m, "__version__", None)
        if mod == "mosek":
            try:
                v = ".".join(map(str, m.Env.getversion()))
            except Exception:
                pass
        out[mod] = str(v)
    return out


def environment() -> dict:
    env = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": _cpu_model(),
        "cpu_logical": os.cpu_count(),
        "cpu_usable": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "versions": _versions(),
        "threads": {k: os.environ[k] for k in _THREAD_VARS if k in os.environ},
    }
    if "jax" in sys.modules:
        try:
            import jax
            env["jax_devices"] = [f"{d} ({getattr(d, 'device_kind', '?')})" for d in jax.devices()]
            env["jax_backend"] = jax.default_backend()
            env["jax_x64"] = bool(jax.config.read("jax_enable_x64"))
        except Exception:
            pass
    from .energy import gpu_info
    env["gpu"] = gpu_info()
    if os.environ.get("BATCHNPA_PLATFORM"):  # e.g. "modal", "colab", "kaggle", "cluster:<name>"
        env["platform"] = os.environ["BATCHNPA_PLATFORM"]
    return env


def _jsonable(x):
    if dataclasses.is_dataclass(x):
        return dataclasses.asdict(x)
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "item"):
        return x.item()
    return str(x)


def append_run(kind: str, settings: dict, results, label: str = "",
               path: str | os.PathLike | None = None, argv=None) -> str:
    """Append one record and return its run_id."""
    path = Path(path) if path else DEFAULT_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "label": label,
        "git": _git(),
        "env": environment(),
        "argv": list(sys.argv[1:] if argv is None else argv),
        "settings": settings,
        "results": results,
    }
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=_jsonable) + "\n")
    return rec["run_id"]
