import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from batchnpa.builder import CHSH_SCENARIO, I3322_SCENARIO, chsh, i3322, random_batch  # noqa: E402
from batchnpa.screen.geometry import cg_to_corr  # noqa: E402
from batchnpa.screen.seesaw import seesaw, strategy_points  # noqa: E402

mp = pytest.importorskip("mpmath")


def test_known_qubit_values():
    d0, d, _ = cg_to_corr(CHSH_SCENARIO, chsh()[None])
    v = seesaw(CHSH_SCENARIO, d)[3][0] + d0[0]
    assert abs(v - 2 * np.sqrt(2)) < 1e-9
    d0, d, _ = cg_to_corr(I3322_SCENARIO, i3322()[None])
    for dim in (2, 3):                       # qubits and qutrits both give 1/4 for I3322
        v = seesaw(I3322_SCENARIO, d, dim=dim, restarts=32, iters=200)[3][0] + d0[0]
        assert abs(v - 0.25) < 1e-6


@pytest.mark.parametrize("dim", [2, 3])
def test_points_against_50_digits(dim):
    """y_true, the exact point of the rescaled strategy, is within e of the computed y."""
    _, d, _ = cg_to_corr(I3322_SCENARIO, random_batch(I3322_SCENARIO, 4, seed_base=9))
    P, A, B, v = seesaw(I3322_SCENARIO, d, dim=dim, restarts=4, iters=20)
    P, A = P * 1.7, A * (1 + 1e-9)           # unnormalized state, norm slightly above 1
    y, e = strategy_points(P, A, B)
    assert (e < 1e-7).all() and np.abs((y * d).sum(1) - v).max() < 1e-7
    H = lambda M: 0.5 * (M + np.conj(np.swapaxes(M, -1, -2)))
    from batchnpa.screen.seesaw import _norm_excess
    eta = np.maximum(_norm_excess(H(A)).max(1), _norm_excess(H(B)).max(1))
    with mp.workdps(50):
        M = lambda Z: mp.matrix([[mp.mpc(float(z.real), float(z.imag)) for z in r] for r in Z])
        for n in range(len(d)):
            Psi, s = M(P[n]), 1 + mp.mpf(float(eta[n]))
            n2 = sum(abs(z) ** 2 for z in Psi)
            tr = lambda X: sum(X[i, i] for i in range(dim))
            As = [M(H(A[n])[x]) / s for x in range(3)]
            Bs = [M(H(B[n])[x]) / s for x in range(3)]
            for X in As + Bs:
                assert max(abs(w) for w in mp.eighe(X, eigvals_only=True)) <= 1
            ex = ([tr(Psi.H * X * Psi) for X in As] + [tr(Psi.H * Psi * Y.T) for Y in Bs]
                  + [tr(Psi.H * X * Psi * Y.T) for X in As for Y in Bs])
            assert max(abs(mp.re(q) / n2 - mp.mpf(float(z))) for q, z in zip(ex, y[n])) <= float(e[n])


def test_native_kernel():
    from batchnpa import native
    from batchnpa.screen.seesaw import seesaw_native
    if not native.available():
        pytest.skip("no C compiler")
    d0, d, _ = cg_to_corr(I3322_SCENARIO, i3322()[None])
    for dim in (2, 3, 4):
        assert abs(seesaw_native(I3322_SCENARIO, d, dim, 64, 400)[3][0] + d0[0] - 0.25) < 1e-6
    _, d, _ = cg_to_corr(I3322_SCENARIO, random_batch(I3322_SCENARIO, 40, seed_base=9))
    ref = seesaw(I3322_SCENARIO, d, restarts=16, iters=200)[3]
    P, A, B, v = seesaw_native(I3322_SCENARIO, d, 2, 16, 200, threads=3)
    assert np.abs(v - ref).max() < 1e-6                        # same optimum from other starts
    y, e = strategy_points(P, A, B)
    assert (e < 1e-10).all() and np.abs((y * d).sum(1) - v).max() < 1e-10
    P1 = seesaw_native(I3322_SCENARIO, d, 2, 16, 200, threads=1)[0]
    assert np.array_equal(P, P1)
    v2 = seesaw_native(I3322_SCENARIO, d, 2, 16, 200, enough=ref - 1e-3)[3]
    assert (v2 >= ref - 1e-3 - 1e-12).all()
