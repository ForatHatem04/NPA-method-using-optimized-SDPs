"""Run the benchmark sweep on Modal GPUs and append the results to the local run log.

    pip install modal && modal setup          # once
    modal run bench_remote/modal_app.py --gpu T4 --preset quick
    modal run bench_remote/modal_app.py --gpu A100 --preset full --label modal-a100
    modal run bench_remote/modal_app.py --gpu "T4,L4,A10G,A100,H100" --preset quick

If you interrupt `modal run`, the remote app can keep running (and billing):
check with `modal app list` and stop it with `modal app stop <app-id>`.

Commit before running: the commit hash is passed to the container (which has
no .git) and stored with every record. The repository is uploaded without
.venv, .git, docs/ and license files (*.lic are never uploaded).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]", "numpy", "scipy", "nvidia-ml-py")
    .add_local_dir(ROOT, remote_path="/root/repo",
                   ignore=[".venv", ".git", "docs", "**/__pycache__", "*.lic", "**/*.lic",
                           "*.egg-info", ".pytest_cache"])
)
app = modal.App("batchnpa-bench", image=image)


@app.function(gpu="T4", timeout=6 * 3600)
def sweep(argv: list[str], env: dict):
    """Run the sweep and yield each log record as soon as it is written, so an
    interrupted run (timeout, preemption) keeps every finished configuration."""
    import os
    import time
    log = Path("/tmp/runs.jsonl")
    proc = subprocess.Popen(["python", "-m", "batchnpa.bench.sweep", *argv, "--log", str(log)],
                            cwd="/root/repo", env={**os.environ, **env})
    pos = 0
    while True:
        finished = proc.poll() is not None
        if log.exists():
            with open(log) as f:
                f.seek(pos)
                chunk = f.read()
            complete = chunk[: chunk.rfind("\n") + 1]
            pos += len(complete)
            for line in complete.splitlines():
                yield line + "\n"
        if finished:
            break
        time.sleep(5)
    if proc.returncode:
        raise RuntimeError(f"sweep exited with code {proc.returncode}")


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


@app.local_entrypoint()
def main(gpu: str = "T4", preset: str = "quick", label: str = "", extra: str = ""):
    if _git("status", "--porcelain", "--untracked-files=no"):
        print("WARNING: uncommitted changes; records will be marked dirty.")
    env = {
        "BATCHNPA_GIT_COMMIT": _git("rev-parse", "--short", "HEAD"),
        "BATCHNPA_GIT_BRANCH": _git("branch", "--show-current"),
        "BATCHNPA_GIT_DIRTY": "1" if _git("status", "--porcelain", "--untracked-files=no") else "0",
        "BATCHNPA_PLATFORM": "modal",
    }
    out = ROOT / "docs" / "runs" / "runs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    for g in [s.strip() for s in gpu.split(",") if s.strip()]:
        argv = ["--preset", preset, "--label", label or f"modal-{g.lower()}-{preset}", *extra.split()]
        print(f"== {g}: {' '.join(argv)}")
        n_rec = 0
        for line in sweep.with_options(gpu=g).remote_gen(argv, {**env, "BATCHNPA_PLATFORM": f"modal:{g}"}):
            with open(out, "a") as f:
                f.write(line)
            n_rec += 1
        print(f"appended {n_rec} record(s) to {out.relative_to(ROOT)}")
