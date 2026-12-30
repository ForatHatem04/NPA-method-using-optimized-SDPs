"""Census: an interrupted and resumed run must equal an uninterrupted one."""
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

ARGS = ["--scenario", "chsh", "--family", "mixed", "--lam", "0.5", "--n", "48", "--chunk", "16",
        "--slots", "16", "--levels", "1,1+AB", "--tol", "1e-5",
        "--polish-solver", "CLARABEL", "--polish-workers", "2"]


def _run(out, extra=(), env_extra=None):
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run([sys.executable, "-m", "batchnpa.bench.census", *ARGS, "--out", str(out), *extra],
                          capture_output=True, text=True, env=env, timeout=900)


@pytest.mark.parametrize("walls", [(), ("--walls", "--wall-workers", "2")])
def test_resume_equals_uninterrupted(tmp_path, walls):
    """With --walls the library is rebuilt from the finished chunks on resume, so the
    screening of later chunks (and everything after it) must be identical too."""
    full = tmp_path / "full.npz"
    r = _run(full, extra=walls)
    assert r.returncode == 0, r.stderr[-2000:]

    part = tmp_path / "part.npz"
    r = _run(part, extra=walls, env_extra={"BATCHNPA_CENSUS_STOP_AFTER": "1"})
    assert r.returncode != 0 and "test hook" in (r.stderr + r.stdout)
    assert (tmp_path / "part.ckpt.npz").exists() and not part.exists()
    r = _run(part, extra=[*walls, "--resume"])
    assert r.returncode == 0 and "resumed from" in r.stdout, r.stderr[-2000:]
    assert not (tmp_path / "part.ckpt.npz").exists()

    a, b = np.load(full), np.load(part)
    for k in a.files:
        if a[k].dtype.kind == "f":
            assert np.allclose(a[k], b[k], equal_nan=True, rtol=0, atol=1e-12), k
        else:
            assert np.array_equal(a[k], b[k]), k


def test_resume_rejects_different_settings(tmp_path):
    part = tmp_path / "x.npz"
    _run(part, env_extra={"BATCHNPA_CENSUS_STOP_AFTER": "1"})
    r = subprocess.run([sys.executable, "-m", "batchnpa.bench.census", *ARGS[:-2], "--tol", "1e-4",
                        "--out", str(part), "--resume"], capture_output=True, text=True, timeout=900)
    assert r.returncode != 0 and "different settings" in (r.stderr + r.stdout)


def test_ipm_polish_matches_admm_polish(tmp_path):
    """Interior-point polish (Clarabel, certified dual) gives bounds no looser than the FP64
    ADMM polish on the same instances, beyond solver tolerance."""
    out = {}
    for s in ("admm", "CLARABEL"):
        p = tmp_path / f"{s}.npz"
        r = _run(p, extra=["--chunk", "48", "--polish-solver", s, "--polish-workers", "2",
                           "--polish-margin", "1"])
        assert r.returncode == 0, r.stderr[-2000:]
        out[s] = np.load(p)
    a, b = out["admm"]["bound_polish"], out["CLARABEL"]["bound_polish"]
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    m = np.isfinite(a)
    if m.any():
        assert np.all(b[m] <= a[m] + 1e-6)
