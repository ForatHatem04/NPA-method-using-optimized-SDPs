"""Non-finite iterates, LAPACK failures in certification, the certified-bound early
stop, and the auto batch mode."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from batchnpa.builder import (I3322_SCENARIO, build_moment_structure, objective_matrices,  # noqa: E402
                              random_batch)
from batchnpa.certify import bounds as cb  # noqa: E402
from batchnpa.certify import certify_batch  # noqa: E402
from batchnpa.solvers import ADMMSettings  # noqa: E402
from batchnpa.solvers.admm_jax import BatchedADMM  # noqa: E402
from batchnpa.solvers.common import auto_slots  # noqa: E402


@pytest.fixture(scope="module")
def problem():
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(I3322_SCENARIO, 16, seed_base=3))
    # tight solve: its primal value is (to ~1e-8) the true optimum
    ref = BatchedADMM(ms, ADMMSettings(tol=1e-10, max_iter=100000), dtype=jnp.float64).solve(C, off)
    return ms, C, off, ref


def test_certify_nonfinite_gives_inf_not_crash(problem):
    ms, C, off, ref = problem
    Y = ref.dual_matrix.copy()
    Y[3, 0, 0] = np.nan
    Y[5] = np.inf
    good = certify_batch(ms, C, off, ref.dual_matrix)
    cert = certify_batch(ms, C, off, Y)
    assert list(np.flatnonzero(~cert["ok"])) == [3, 5]
    assert np.isinf(cert["bound"][[3, 5]]).all()
    keep = np.setdiff1d(np.arange(len(C)), [3, 5])
    assert np.array_equal(cert["bound"][keep], good["bound"][keep])
    assert np.isinf(cb.certify_instance(ms, C[3], off[3], Y[3]).bound)


def test_certify_lapack_failure_falls_back_to_gershgorin(problem, monkeypatch):
    ms, C, off, ref = problem
    good = certify_batch(ms, C, off, ref.dual_matrix)
    real = np.linalg.eigvalsh

    def flaky(A):  # batched call fails; instance 2 fails alone too
        if A.ndim == 3 or np.array_equal(A, flaky.bad):
            raise np.linalg.LinAlgError("Eigenvalues did not converge")
        return real(A)
    Y = ref.dual_matrix
    Ys = 0.5 * (Y + np.swapaxes(Y, -1, -2))
    flat = ms.cls.ravel()
    # the matrix certification actually decomposes (after its group shift) for instance 2
    free = ~ms.fixed_mask
    cnt = ms.counts.astype(float)
    shift = np.where(free, np.bincount(flat, C[2].ravel(), ms.G) / cnt
                     - np.bincount(flat, Ys[2].ravel(), ms.G) / cnt, 0.0)
    flaky.bad = Ys[2] + shift[ms.cls]
    monkeypatch.setattr(cb.np.linalg, "eigvalsh", flaky)
    cert = certify_batch(ms, C, off, Y)
    assert cert["ok"].all() and np.isfinite(cert["bound"]).all()
    others = np.arange(len(C)) != 2
    assert np.allclose(cert["bound"][others], good["bound"][others], rtol=0, atol=1e-12)
    assert cert["bound"][2] >= good["bound"][2] - 1e-12      # Gershgorin: valid, looser


@pytest.mark.parametrize("proj", ["eigh", "poly-single"])
def test_nonfinite_instance_is_isolated(problem, proj):
    ms, C, off, ref = problem
    Cb = C.copy()
    Cb[4, 1, 2] = Cb[4, 2, 1] = np.nan
    st = ADMMSettings(tol=1e-7, psd_projection=proj, slots=8)
    solver = BatchedADMM(ms, st, dtype=jnp.float64)
    res, cert, _ = solver.solve_certify(Cb, off, workers=2)
    assert res.meta["nonfinite"] == 1
    assert res.iters[4] < 1000                       # left at once, not run to max_iter
    assert not cert["ok"][4] and np.isinf(cert["bound"][4])
    others = np.arange(len(C)) != 4
    assert cert["ok"][others].all() and res.converged[others].all()
    assert np.allclose(res.primal_value[others], ref.primal_value[others], atol=1e-5)


def test_cert_stop_by_target(problem):
    ms, C, off, ref = problem
    exact = certify_batch(ms, C, off, ref.dual_matrix)["bound"]
    st = ADMMSettings(tol=1e-9, max_iter=20000, slots=8, cert_every=100)
    solver = BatchedADMM(ms, st, dtype=jnp.float64)
    # unreachable target: nothing stops early, identical to a plain solve
    plain = BatchedADMM(ms, ADMMSettings(tol=1e-9, max_iter=20000, slots=8),
                        dtype=jnp.float64).solve(C, off)
    none = solver.solve(C, off, target=np.full(len(C), -np.inf))
    assert none.meta["cert_stopped"] == 0
    assert np.array_equal(none.iters, plain.iters)
    # loose target (well above the optimum): every instance stops early, bound still valid
    tgt = exact + 0.05 * np.abs(exact) + 0.05
    res, cert, _ = solver.solve_certify(C, off, workers=2, target=tgt)
    assert res.meta["cert_stopped"] >= len(C) // 2
    assert np.median(res.iters) < np.median(plain.iters)
    assert np.all(cert["bound"] >= ref.primal_value - 1e-6)     # never below the optimum


def test_cert_stop_by_gap(problem):
    ms, C, off, ref = problem
    st = ADMMSettings(tol=1e-10, max_iter=20000, cert_every=100, cert_gap=1e-2, cert_max_r=1e-4)
    res, cert, _ = BatchedADMM(ms, st, dtype=jnp.float64).solve_certify(C, off, workers=2)
    assert res.meta["cert_stopped"] > 0
    assert res.stopped_early.sum() == res.meta["cert_stopped"]
    assert np.all(cert["bound"] >= ref.primal_value - 1e-6)
    # heuristic: tightness not guaranteed, but at level 1+AB with this gate it holds
    assert np.all(cert["bound"] - ref.primal_value < 2e-2)
    assert np.median(res.iters) < np.median(ref.iters)


def test_auto_slots():
    assert auto_slots(64, 28) is None          # small batch: masking
    assert auto_slots(4096, 5) is None         # tiny matrices (CHSH): masking
    assert auto_slots(1024, 16) == 256
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    s = BatchedADMM(ms, ADMMSettings(slots="auto"), dtype=jnp.float64)
    assert s.padded_size(64) == 64 and s.padded_size(1024) == 256


def test_verified_lam_max_bound():
    """The Cholesky proof never certifies a value below lambda_max, and succeeds just above."""
    from batchnpa.certify.bounds import _lam_max_ub, _verified_lam_max_ub
    rng = np.random.default_rng(3)
    for n in (7, 28, 52):
        A = rng.standard_normal((64, n, n))
        Y = (A + A.transpose(0, 2, 1)) / 2
        lam = np.linalg.eigvalsh(Y)[:, -1]
        assert np.all(np.isinf(_verified_lam_max_ub(Y, lam - 1e-6)))     # tI - Y indefinite
        for off in (-1e-13, 0.0, 1e-12):                                 # at the rounding level
            ub = _verified_lam_max_ub(Y, lam + off)
            f = np.isfinite(ub)
            assert np.all(ub[f] >= lam[f])
        l2, ub = _lam_max_ub(Y)
        assert np.all(np.isfinite(ub)) and np.all(ub >= lam) and np.all(ub - lam < 1e-9)
