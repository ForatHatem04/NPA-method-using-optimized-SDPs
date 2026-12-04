"""Run the benchmark sweep on Modal GPUs; results persist on a Modal Volume.

    pip install modal && modal setup                                   # once
    modal run --detach bench_remote/modal_app.py::main --gpu T4 --preset gpu
    modal run --detach bench_remote/modal_app.py::main --gpu "A100,H100" --preset gpu --label paper
    modal run bench_remote/modal_app.py::fetch                         # results -> docs/runs/runs.jsonl

Robustness:
* --detach keeps the app running if the terminal closes or Ctrl+C is pressed.
* Every finished configuration is appended to /results/<name>.jsonl on the
  Volume "batchnpa-results" and committed immediately, so nothing finished is
  lost if the run is killed.
* The sweep runs with --resume: relaunching the same command continues from
  the first unfinished configuration.
* `fetch` copies the run-log records from the Volume into docs/runs/runs.jsonl,
  skipping records already there (by run_id).

To stop a detached run: `modal app list`, then `modal app stop <app-id>`.

Commit before running: the commit hash is passed to the container (which has
no .git) and stored with every record. The repository is uploaded without
.venv, .git, docs/ and license files (*.lic are never uploaded).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "batchnpa-results"

image = (
    # Python 3.12: JAX 0.12.x has no 3.11 wheels.
    modal.Image.debian_slim(python_version="3.12")
    # Pinned to the same JAX as bench_remote/gpu_benchmark.ipynb (Colab/Kaggle) and the
    # laptop CPU environment, so GPU results are comparable across platforms.
    # absl-py is needed by Pallas GPU registration.
    .pip_install("jax[cuda12]==0.12.1", "numpy", "scipy", "nvidia-ml-py", "absl-py")
    .add_local_dir(ROOT, remote_path="/root/repo",
                   ignore=[".venv", ".git", "docs", "results", "**/__pycache__", "*.lic", "**/*.lic",
                           "*.egg-info", ".pytest_cache"])
)
app = modal.App("batchnpa-bench", image=image)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


@app.function(gpu="T4", cpu=8.0, timeout=24 * 3600, volumes={"/results": vol})
def sweep(argv: list[str], env: dict, name: str) -> int:
    """Run the sweep in-process; commit the Volume after every configuration."""
    import os
    import sys
    os.environ.update(env)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, "/root/repo")
    os.chdir("/root/repo")
    from batchnpa.bench.sweep import main as sweep_main

    rows = sweep_main([*argv, "--out", f"/results/{name}.jsonl", "--resume",
                       "--log", f"/results/{name}.runs.jsonl"],
                      on_row=lambda row: vol.commit())
    vol.commit()
    return len(rows)


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


@app.local_entrypoint()
def main(gpu: str = "T4", preset: str = "gpu", label: str = "", extra: str = "", wait: bool = True):
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    if dirty:
        print("WARNING: uncommitted changes; records will be marked dirty.")
    env = {
        "BATCHNPA_GIT_COMMIT": _git("rev-parse", "--short", "HEAD"),
        "BATCHNPA_GIT_BRANCH": _git("branch", "--show-current"),
        "BATCHNPA_GIT_DIRTY": "1" if dirty else "0",
    }
    calls = []
    for g in [s.strip() for s in gpu.split(",") if s.strip()]:
        name = f"{label or 'sweep'}-{g.lower()}-{preset}"
        argv = ["--preset", preset, "--label", name, *extra.split()]
        call = sweep.with_options(gpu=g).spawn(argv, {**env, "BATCHNPA_PLATFORM": f"modal:{g}"}, name)
        print(f"== {g}: started {name} (call {call.object_id}); results on Volume "
              f"{VOLUME}:/{name}.jsonl")
        calls.append((g, call))
    if not wait:
        print("Not waiting. Run with --detach so the app keeps running, then "
              "`modal run bench_remote/modal_app.py::fetch` later.")
        return
    for g, call in calls:
        print(f"== {g}: {call.get()} configuration(s) done")
    _fetch()


@app.local_entrypoint()
def fetch():
    """Copy run-log records from the Volume into docs/runs/runs.jsonl."""
    _fetch()


def _fetch():
    """Copy run-log records from the Volume into docs/runs/runs.jsonl (no duplicates),
    and the plain per-configuration files into results/modal/."""
    out = ROOT / "docs" / "runs" / "runs.jsonl"
    have = set()
    if out.exists():
        for line in open(out):
            try:
                have.add(json.loads(line)["run_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    added = 0
    local_dir = ROOT / "results" / "modal"
    local_dir.mkdir(parents=True, exist_ok=True)
    for entry in vol.listdir("/"):
        path = entry.path.lstrip("/")
        data = b"".join(vol.read_file(path)).decode()
        if path.endswith(".runs.jsonl"):
            with open(out, "a") as f:
                for line in data.splitlines():
                    if line.strip() and json.loads(line)["run_id"] not in have:
                        f.write(line + "\n")
                        added += 1
        elif path.endswith(".jsonl"):
            (local_dir / path).write_text(data)
    print(f"added {added} new record(s) to {out.relative_to(ROOT)}; raw files in {local_dir.relative_to(ROOT)}")
