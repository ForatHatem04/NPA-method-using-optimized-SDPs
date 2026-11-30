import numpy as np
import pytest

from batchnpa.builder import (CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure, chsh, cglmp,
                              family_batch, i3322, objective_matrices, random_batch)
from batchnpa.certify import certify_batch
from batchnpa.solvers import ADMMSettings, admm_numpy

TSIRELSON = 2 * np.sqrt(2)


# --------------------------------------------------------------- projections
@pytest.fixture
def ms_i3322():
    return build_moment_structure(I3322_SCENARIO, "1+AB")


def test_affine_projection_lands_in_set_and_is_idempotent(ms_i3322):
    ms = ms_i3322
    rng = np.random.default_rng(0)
    V = rng.standard_normal((3, ms.n, ms.n))
    P = admm_numpy.proj_affine(V, ms)
    for g in range(ms.G):
        vals = P[:, ms.cls == g]
        assert np.allclose(vals, vals[:, :1])
        if ms.fixed_mask[g]:
            assert np.allclose(vals, ms.fixed_vals[g])
    assert np.allclose(admm_numpy.proj_affine(P, ms), P)


def test_psd_projection_lands_in_cone_and_is_idempotent():
    rng = np.random.default_rng(1)
    V = rng.standard_normal((4, 7, 7))
    P = admm_numpy.proj_psd(V)
    assert np.linalg.eigvalsh(P).min() > -1e-12
    assert np.allclose(admm_numpy.proj_psd(P), P)


# --------------------------------------------------------------- known values
def _solve_numpy(sc_level, cg, tol=1e-7):
    ms = build_moment_structure(*sc_level)
    C, off = objective_matrices(ms, cg)
    res = admm_numpy.solve(ms, C, off, ADMMSettings(tol=tol, check_every=10))
    cert = certify_batch(ms, C, off, res.dual_matrix, workers=1)
    return res, cert


def test_chsh_level1_numpy():
    res, cert = _solve_numpy((CHSH_SCENARIO, "1"), chsh())
    assert res.converged.all()
    assert abs(res.primal_value[0] - TSIRELSON) < 1e-4
    assert cert["bound"][0] >= TSIRELSON - 1e-12          # never below the true value
    assert cert["bound"][0] <= TSIRELSON + 1e-4


def test_cglmp3_level_1AB():
    from batchnpa.builder import CGLMP3_SCENARIO
    _, cert = _solve_numpy((CGLMP3_SCENARIO, "1+AB"), cglmp(3))
    # Quantum maximum 1 + sqrt(11/3) ~ 2.9149, already reached at level 1+AB.
    assert abs(cert["bound"][0] - (1 + np.sqrt(11 / 3))) < 1e-3


def test_i3322_level_1AB():
    _, cert = _solve_numpy((I3322_SCENARIO, "1+AB"), i3322())
    # Quantum value ~0.25087; NPA 1+AB is slightly above it.
    assert 0.2508 < cert["bound"][0] < 0.2515


def test_certified_bound_safe_on_random_batch():
    ms = build_moment_structure(I3322_SCENARIO, "1")
    C, off = objective_matrices(ms, random_batch(I3322_SCENARIO, 8, seed_base=3))
    loose = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-3, check_every=10))
    tight = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-8, check_every=10, max_iter=50000))
    b_loose = certify_batch(ms, C, off, loose.dual_matrix)["bound"]
    b_tight = certify_batch(ms, C, off, tight.dual_matrix)["bound"]
    # Any dual gives a valid bound: loose bounds must not undercut the tight optimum.
    assert np.all(b_loose >= tight.primal_value - 1e-5)
    assert np.all(b_tight >= tight.primal_value - 1e-5)
    assert np.all(b_tight - tight.primal_value < 1e-4)
