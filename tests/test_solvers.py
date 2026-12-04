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
    # NPA level 1+AB value, cross-checked with Clarabel: 0.2514709.
    # (Level 1: 0.375, level 2: 0.2509398, quantum limit ~0.25087.)
    assert 0.2514709 - 1e-6 <= cert["bound"][0] <= 0.2514709 + 1e-5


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


def test_previously_stalling_instance_converges():
    """I3322 1+AB random instance (seed 44) stalled when rho was adapted every 50
    iterations: rho oscillated and the residual grew from 2e-5 back to 9e-3."""
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(I3322_SCENARIO, 1, seed_base=0, start=44))
    res = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-6))
    assert res.converged.all() and res.iters[0] < 10000
    cert = certify_batch(ms, C, off, res.dual_matrix)
    assert abs(cert["bound"][0] - 5.645789167528861) < 1e-4   # Clarabel value


def test_batched_certification_matches_per_instance():
    from batchnpa.certify.bounds import certify_instance
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(I3322_SCENARIO, 37, seed_base=2))
    res = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-4, check_every=10))
    Y = res.dual_matrix
    batched = certify_batch(ms, C, off, Y, chunk=8, workers=3)
    single = np.array([certify_instance(ms, C[b], off[b], Y[b]).bound for b in range(37)])
    assert np.allclose(batched["bound"], single, rtol=0, atol=1e-12)
