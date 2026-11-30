"""Factorization-free polynomial PSD projection (Kang et al., arXiv:2507.09165)."""
import numpy as np
import pytest

from batchnpa.builder import I3322_SCENARIO, build_moment_structure, objective_matrices, random_batch
from batchnpa.certify import certify_batch
from batchnpa.solvers import ADMMSettings, admm_numpy
from batchnpa.solvers.admm_numpy import proj_psd
from batchnpa.solvers.polyproj import HALF, SINGLE, gemm_count, proj_psd_poly_numpy


def _rel_err(P, ref, V):
    return np.linalg.norm(P - ref, axis=(1, 2)) / np.linalg.norm(V, axis=(1, 2))


def test_coefficients_and_gemm_counts_match_paper():
    assert len(SINGLE) == 10 and len(HALF) == 7
    assert gemm_count("poly-single") == 31 and gemm_count("poly-half") == 22
    # Paper Table 1, first refined single-precision component.
    assert SINGLE[0] == (8.3119043343, -23.0739115930, 16.4664144722)


@pytest.mark.parametrize("n", [5, 16, 41])
def test_poly_single_accuracy(n):
    V = np.random.default_rng(n).standard_normal((50, n, n))
    e = _rel_err(proj_psd_poly_numpy(V, "poly-single", np.float32), proj_psd(V), V)
    assert e.max() < 1e-5


def test_poly_half_fp16_accuracy_and_no_overflow():
    V = np.random.default_rng(0).standard_normal((50, 28, 28))
    P = proj_psd_poly_numpy(V, "poly-half", np.float16)
    assert np.isfinite(P).all()
    assert np.median(_rel_err(P, proj_psd(V), V)) < 5e-3


def test_admm_with_poly_matches_eigh_and_screen_bounds_are_safe():
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(I3322_SCENARIO, 8, seed_base=5))
    exact = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-9, max_iter=100000))
    opt = exact.primal_value
    poly = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-6, psd_projection="poly-single"),
                            dtype=np.float32)
    b_poly = certify_batch(ms, C, off, poly.dual_matrix)["bound"]
    assert poly.converged.all()
    assert np.all(b_poly >= opt - 1e-6) and np.all(b_poly - opt < 1e-3)
    # FP16 never converges, but its certified bounds must still be valid (just looser).
    coarse = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-6, max_iter=200, check_every=50,
                                                       psd_projection="poly-half",
                                                       poly_dtype="float16"), dtype=np.float32)
    b_coarse = certify_batch(ms, C, off, coarse.dual_matrix)["bound"]
    assert np.all(b_coarse >= opt - 1e-6)


def test_jax_poly_matches_numpy():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from batchnpa.solvers.polyproj import make_proj_psd_poly_jax

    V = np.random.default_rng(1).standard_normal((20, 16, 16)).astype(np.float32)
    Pj = np.asarray(jax.jit(make_proj_psd_poly_jax("poly-single", None, "highest"))(jnp.asarray(V)))
    Pn = proj_psd_poly_numpy(V, "poly-single")
    assert np.allclose(Pj, Pn, atol=1e-5 * np.abs(V).max())


@pytest.mark.parametrize("n", [7, 28, 41])
def test_fused_kernel_matches_unfused(n):
    """Pallas kernel (interpreter on CPU) == unfused polynomial projection; padding is exact."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from batchnpa.solvers.polyproj import make_proj_psd_poly_fused, make_proj_psd_poly_jax
    V = np.random.default_rng(n).standard_normal((4, n, n)).astype(np.float32)
    f = make_proj_psd_poly_fused("poly-single", n)
    u = make_proj_psd_poly_jax("poly-single", None, "highest")
    Pf, Pu = np.asarray(jax.jit(f)(jnp.asarray(V))), np.asarray(jax.jit(u)(jnp.asarray(V)))
    assert np.allclose(Pf, Pu, atol=2e-5 * np.abs(V).max())
    assert make_proj_psd_poly_fused("poly-single", 88) is None  # too big to keep on chip


def test_admm_with_fused_projection():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from batchnpa.builder import CHSH_SCENARIO
    from batchnpa.solvers.admm_jax import BatchedADMM
    ms = build_moment_structure(CHSH_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(CHSH_SCENARIO, 6, seed_base=1))
    a = BatchedADMM(ms, ADMMSettings(tol=1e-5, psd_projection="poly-single"), dtype=jnp.float32).solve(C, off)
    b = BatchedADMM(ms, ADMMSettings(tol=1e-5, psd_projection="poly-single-fused"), dtype=jnp.float32).solve(C, off)
    assert b.converged.all()
    assert np.allclose(a.primal_value, b.primal_value, atol=1e-4)
