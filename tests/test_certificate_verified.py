"""Phase 1: the certificate is a rigorous upper bound, floating-point error included.

Exact references are computed with mpmath at 50 significant digits from the very
floating-point inputs the certificate sees."""
import numpy as np
import pytest

mpmath = pytest.importorskip("mpmath")
from mpmath import mp  # noqa: E402

from batchnpa.builder import (CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure,  # noqa: E402
                              family_batch, objective_matrices, random_batch)
from batchnpa.certify.bounds import _lam_max_ub, certify_batch, shifted_dual  # noqa: E402
from batchnpa.solvers import ADMMSettings, admm_numpy  # noqa: E402

mp.dps = 50


def _lam_max_exact(Y):
    return max(mp.eigsy(mp.matrix(Y.tolist()), eigvals_only=True))


def _certificate_exact(ms, C, off, Y):
    """Exact (50-digit) value of offset + sum_fixed v_g r_g + sum_free |r_k| + n max(0, lam_max)
    for the floating-point C and Y, i.e. what the certificate must upper-bound."""
    r = [mp.mpf(0)] * ms.G
    for (i, j), g in np.ndenumerate(ms.cls):
        r[g] += mp.mpf(float(C[i, j])) - mp.mpf(float(Y[i, j]))
    val = mp.mpf(float(off))
    for g in range(ms.G):
        val += mp.mpf(float(ms.fixed_vals[g])) * r[g] if ms.fixed_mask[g] else abs(r[g])
    return val + ms.n * max(mp.mpf(0), _lam_max_exact(Y))


@pytest.mark.parametrize("n", [5, 7, 16, 28])
def test_lam_max_bound_vs_mpmath_random(n):
    rng = np.random.default_rng(n)
    A = rng.standard_normal((12, n, n))
    Y = (A + A.transpose(0, 2, 1)) / 2
    # also matrices on the PSD boundary (lambda_max = 0 in exact arithmetic before rounding)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = -np.abs(rng.standard_normal(n)); ev[-1] = 0.0
    Z = (Q * ev) @ Q.T
    Y = np.concatenate([Y, ((Z + Z.T) / 2)[None] * np.array([1e-6, 1.0, 1e6])[:, None, None]])
    _, ub = _lam_max_ub(Y)
    for k in range(len(Y)):
        assert mp.mpf(float(ub[k])) >= _lam_max_exact(Y[k])


@pytest.mark.parametrize("scenario,level,family", [(CHSH_SCENARIO, "1", "chsh"),
                                                   (I3322_SCENARIO, "1+AB", "random")])
def test_certificate_vs_mpmath_real_duals(scenario, level, family):
    ms = build_moment_structure(scenario, level)
    cg = family_batch("chsh", 4)[1] if family == "chsh" else random_batch(scenario, 4, seed_base=5)
    C, off = objective_matrices(ms, cg)
    res = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-6, check_every=10, max_iter=20000))
    cert = certify_batch(ms, C, off, res.dual_matrix)
    Y = shifted_dual(ms, C, res.dual_matrix)
    for b in range(len(C)):
        exact = _certificate_exact(ms, C[b], off[b], Y[b])
        assert mp.mpf(float(cert["bound"][b])) >= exact
        assert float(cert["bound"][b]) - float(exact) < 1e-9 * max(1.0, abs(float(exact)))
    if family == "chsh":
        assert np.all(cert["bound"] >= 2 * np.sqrt(2))
