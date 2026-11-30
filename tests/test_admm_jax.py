import numpy as np
import pytest

jax = pytest.importorskip("jax")

from batchnpa.builder import (CHSH_SCENARIO, build_moment_structure, family_batch,  # noqa: E402
                              objective_matrices, random_batch)
from batchnpa.certify import certify_batch  # noqa: E402
from batchnpa.solvers import ADMMSettings, admm_numpy  # noqa: E402

TSIRELSON = 2 * np.sqrt(2)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_chsh_level1_jax_batch(dtype):
    if dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from batchnpa.solvers.admm_jax import BatchedADMM

    ms = build_moment_structure(CHSH_SCENARIO, "1")
    _, cg = family_batch("chsh", 16)
    C, off = objective_matrices(ms, cg)
    tol = 1e-5 if dtype == "float32" else 1e-8
    solver = BatchedADMM(ms, ADMMSettings(tol=tol), dtype=getattr(jnp, dtype))
    res = solver.solve(C, off)
    cert = certify_batch(ms, C, off, res.dual_matrix)
    assert res.converged.all()
    assert np.all(cert["bound"] >= TSIRELSON - 1e-12)
    assert np.all(cert["bound"] <= TSIRELSON + (1e-3 if dtype == "float32" else 1e-5))


def test_jax_matches_numpy_on_random_batch():
    import jax.numpy as jnp
    from batchnpa.solvers.admm_jax import BatchedADMM

    ms = build_moment_structure(CHSH_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(CHSH_SCENARIO, 32, seed_base=11))
    st = ADMMSettings(tol=1e-5)
    rj = BatchedADMM(ms, st, dtype=jnp.float32).solve(C, off)
    rn = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-8, check_every=10, max_iter=50000))
    bj = certify_batch(ms, C, off, rj.dual_matrix)["bound"]
    assert np.all(bj >= rn.primal_value - 1e-5)
    assert np.all(bj - rn.primal_value < 5e-3)
