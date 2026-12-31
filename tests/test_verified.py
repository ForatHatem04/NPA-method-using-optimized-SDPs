"""The verified certificate: Rump's Cholesky test against 50-digit eigenvalues, and the
whole bound against exact rational arithmetic."""
from fractions import Fraction

import numpy as np
import pytest

from batchnpa.builder import (CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure, chsh, i3322,
                              objective_matrices, random_batch)
from batchnpa.certify import certify_batch
from batchnpa.certify.bounds import aligned_dual
from batchnpa.certify.verified import below, gershgorin_upper, verified_lam_max
from batchnpa.solvers import ADMMSettings, admm_numpy

mp = pytest.importorskip("mpmath")


def exact_lam_max(Y):
    with mp.workdps(50):
        return max(mp.eigsy(mp.matrix(Y.tolist()), eigvals_only=True))


def _dual(sc, level, cg, tol=1e-7):
    ms = build_moment_structure(sc, level)
    C, off = objective_matrices(ms, cg)
    res = admm_numpy.solve(ms, C, off, ADMMSettings(tol=tol, check_every=10, max_iter=4000))
    return ms, C, off, res.dual_matrix


@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_bound_is_above_the_exact_eigenvalue(n):
    rng = np.random.default_rng(n)
    A = rng.standard_normal((30, n, n)) * 10.0 ** rng.integers(-12, 12, (30, 1, 1))
    A[10:20] = -A[10:20] @ A[10:20].transpose(0, 2, 1)             # negative semidefinite
    A[20:25, :, : n // 2] = 0                                      # rank deficient
    A = A + A.transpose(0, 2, 1)
    lam, ub = verified_lam_max(A)
    for a, b in zip(A, ub):
        e = exact_lam_max(a)
        assert mp.mpf(float(b)) >= e
        assert float(mp.mpf(float(b)) - e) <= 1e-12 * n * np.abs(a).sum(axis=1).max()


@pytest.mark.parametrize("sc,level,cg", [(CHSH_SCENARIO, "1", chsh()), (I3322_SCENARIO, "1", i3322()),
                                         (I3322_SCENARIO, "1+AB", i3322())])
def test_bound_on_real_duals(sc, level, cg):
    ms, C, off, Y = _dual(sc, level, cg)
    Ya = aligned_dual(ms, C, Y)
    lam, ub = verified_lam_max(Ya)
    e = exact_lam_max(Ya[0])
    assert mp.mpf(float(ub[0])) >= e
    assert float(mp.mpf(float(ub[0])) - e) <= 1e-12 * (1 + np.linalg.norm(Ya[0]))


def test_just_below_the_eigenvalue_is_never_proven():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((200, 12, 12))
    A = A + A.transpose(0, 2, 1)
    lam = np.linalg.eigvalsh(A)[:, -1]
    scale = np.abs(A).sum(-1).max(-1)
    assert not below(A, lam - 1e-13 * scale).any()
    assert below(A, lam + 1e-11 * scale).all()


def test_zero_nonfinite_and_asymmetric_input():
    Z = np.zeros((3, 4, 4))
    Z[1, 0, 0] = np.nan
    lam, ub = verified_lam_max(Z)
    assert np.isinf(ub[1]) and 0 <= ub[0] < 1e-200 and 0 <= ub[2] < 1e-200
    Z[1] = 0
    Z[2, 0, 1] = 1.0
    with pytest.raises(ValueError):
        verified_lam_max(Z)


def test_failed_first_attempt_retries(monkeypatch):
    """A computed eigenvalue that is far too small still ends in a valid bound."""
    from batchnpa.certify import verified as v
    rng = np.random.default_rng(3)
    A = rng.standard_normal((20, 8, 8))
    A = A + A.transpose(0, 2, 1)
    true = np.linalg.eigvalsh(A)[:, -1]
    monkeypatch.setattr(v, "_eigvalsh_max", lambda Y: true - 1e-10)
    _, ub = v.verified_lam_max(A)
    assert (ub >= true - 1e-13).all() and (ub <= gershgorin_upper(A)).all()
    monkeypatch.setattr(v, "_eigvalsh_max", lambda Y: true - 100)
    assert np.array_equal(v.verified_lam_max(A)[1], gershgorin_upper(A))


def exact_bound(ms, cg, Y, size):
    """The certificate formula in exact arithmetic for the stored dual Y."""
    from batchnpa.builder.objectives import cg_group_map
    F = Fraction
    w = [F(0)] * ms.G
    M = cg_group_map(ms)
    for t in range(1, len(cg)):
        w[int(M[t].argmax())] += F(float(cg[t]))
    for i in range(ms.n):
        for j in range(ms.n):
            w[ms.cls[i, j]] -= F(float(Y[i, j]))
    v = F(float(cg[0]))
    for g in range(ms.G):
        v += F(float(ms.fixed_vals[g])) * w[g] if ms.fixed_mask[g] else abs(w[g])
    with mp.workdps(50):
        lam = max(mp.mpf(0), exact_lam_max(Y))
        return mp.mpf(v.numerator) / v.denominator + size * lam


@pytest.mark.parametrize("level", ["1", "1+AB"])
def test_whole_bound_against_exact_arithmetic(level):
    """bound >= the exact value of the formula, for converged and badly converged duals."""
    cg = np.concatenate([i3322()[None], random_batch(I3322_SCENARIO, 5, seed_base=11) * 1e3])
    for tol in (1e-2, 1e-8):
        ms, C, off, Y = _dual(I3322_SCENARIO, level, cg, tol)
        b = certify_batch(ms, C, off, Y, workers=1)["bound"]
        Ya = aligned_dual(ms, C, Y)
        for k in range(len(cg)):
            e = exact_bound(ms, cg[k], Ya[k], ms.n)
            assert mp.mpf(float(b[k])) >= e
            assert float(mp.mpf(float(b[k])) - e) <= 1e-11 * (1 + np.abs(C[k]).sum())


def test_chsh_level1_stays_tight():
    ms, C, off, Y = _dual(CHSH_SCENARIO, "1", chsh(), 1e-9)
    new = certify_batch(ms, C, off, Y)["bound"][0]
    old = certify_batch(ms, C, off, Y, rigorous=False)["bound"][0]
    with mp.workdps(50):
        assert mp.mpf(float(new)) >= 2 * mp.sqrt(2)
    assert new <= 2 * np.sqrt(2) + 1e-6 and abs(new - old) < 1e-12
