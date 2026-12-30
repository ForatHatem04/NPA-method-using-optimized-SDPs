"""In-place escalation (PASC27 Phase 5): 1+AB -> L2 by flipping mask bits."""
import os
import subprocess
import sys

import numpy as np
import pytest

from batchnpa.builder import I3322_SCENARIO, build_moment_structure, objective_matrices, random_batch
from batchnpa.builder.masks import escalate_state, level_mask

jax = pytest.importorskip("jax")


def _state(B, n, rng):
    A = rng.standard_normal((3, B, n, n))
    A = A + A.transpose(0, 1, 3, 2)
    return {"X": A[0], "Z": A[1], "U": A[2], "rho": rng.uniform(0.5, 2, B)}


def test_escalate_state_fills_from_groups_and_keeps_dual():
    ms = build_moment_structure(I3322_SCENARIO, "2")
    B, n = 3, ms.n
    rng = np.random.default_rng(0)
    st = _state(B, n, rng)
    m_old = np.broadcast_to(level_mask(ms, "1+AB"), (B, n)).copy()
    m_new = np.ones((B, n), bool)
    out = escalate_state(ms, st, m_old, m_new, "reset", rho0=1.0)
    ins = m_old[:, :, None] & m_old[:, None, :]
    # old block untouched in X, Z; U rescaled so that rho * U (the dual) is unchanged
    assert np.array_equal(out["X"][ins], st["X"][ins])
    Y_old = st["rho"][:, None, None] * st["U"]
    assert np.allclose((out["rho"][:, None, None] * out["U"])[ins], Y_old[ins], rtol=1e-14)
    assert np.all(out["U"][~ins] == 0) and np.all(out["rho"] == 1.0) and np.all(out["iters"] == 0)
    # new entries: group mean over the old block where the group occurs there, else Gamma0 = I
    for b in range(B):
        for i in range(n):
            for j in range(n):
                if ins[b, i, j]:
                    continue
                g = ms.cls[i, j]
                sel = (ms.cls == g) & ins[b]
                want = st["X"][b][sel].mean() if sel.any() else float(i == j)
                assert np.isclose(out["X"][b, i, j], want)
    kept = escalate_state(ms, st, m_old, m_new, "keep")
    assert np.array_equal(kept["rho"], st["rho"]) and np.array_equal(kept["U"][ins], st["U"][ins])
    with pytest.raises(ValueError):
        escalate_state(ms, st, m_new, m_old)


@pytest.mark.parametrize("rho_mode", ["reset", "keep"])
def test_warm_started_l2_matches_cold_l2(rho_mode):
    """The escalated solve is a valid L2 certificate: same bound as a cold L2 solve
    (to solver tolerance), with fewer iterations in total."""
    import jax.numpy as jnp
    from batchnpa.certify.bounds import certify_batch
    from batchnpa.solvers import ADMMSettings
    from batchnpa.solvers.admm_jax import BatchedADMM
    ms = build_moment_structure(I3322_SCENARIO, "2")
    cg = random_batch(I3322_SCENARIO, 8, seed_base=3)
    C, off = objective_matrices(ms, cg)
    st = ADMMSettings(tol=1e-6, max_iter=20000, psd_projection="eigh")
    sol = BatchedADMM(ms, st, dtype=jnp.float64, masked=True)
    m_ab = np.broadcast_to(level_mask(ms, "1+AB"), (8, ms.n)).copy()
    m_2 = np.ones((8, ms.n), bool)
    r_ab = sol.solve(C, off, mask=m_ab)
    init = escalate_state(ms, {"X": r_ab.X, "Z": r_ab.Z, "U": r_ab.U, "rho": r_ab.rho},
                          m_ab, m_2, rho_mode, st.rho0)
    warm = sol.solve(C, off, mask=m_2, init=init)
    cold = sol.solve(C, off, mask=m_2)
    cert = lambda r: certify_batch(ms, C, off, r.scale[:, None, None] * r.rho[:, None, None] * r.U)["bound"]
    bw, bc = cert(warm), cert(cold)
    assert np.all(np.isfinite(bw)) and np.allclose(bw, bc, atol=1e-4)
    assert warm.converged.all()
    print(rho_mode, "warm iters", warm.iters.sum(), "cold iters", cold.iters.sum())


def test_census_inplace_runs(tmp_path):
    args = ["--scenario", "chsh", "--family", "mixed", "--lam", "0.5", "--n", "32", "--chunk", "16",
            "--slots", "16", "--levels", "1,1+AB,2", "--tol", "1e-5", "--polish-solver", "CLARABEL",
            "--polish-workers", "2"]
    out = {}
    for mode in ("staged", "inplace"):
        p = tmp_path / f"{mode}.npz"
        r = subprocess.run([sys.executable, "-m", "batchnpa.bench.census", *args, "--escalate", mode,
                            "--out", str(p)], capture_output=True, text=True, timeout=900, env=os.environ)
        assert r.returncode == 0, r.stderr[-2000:]
        out[mode] = np.load(p)
    a, b = out["staged"], out["inplace"]
    assert np.array_equal(a["settled_at"] >= 0, b["settled_at"] >= 0)
