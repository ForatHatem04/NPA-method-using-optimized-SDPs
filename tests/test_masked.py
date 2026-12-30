"""PASC27 phase 2: masked heterogeneous batching."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from batchnpa.builder import (I3322_SCENARIO, build_moment_structure, objective_matrices,  # noqa: E402
                              random_batch)
from batchnpa.builder.masks import check_masks, level_mask, mask_from_words, restrict  # noqa: E402
from batchnpa.certify import certify_batch  # noqa: E402
from batchnpa.solvers import ADMMSettings  # noqa: E402
from batchnpa.solvers.admm_jax import BatchedADMM  # noqa: E402

L2 = build_moment_structure(I3322_SCENARIO, "2")
AB = build_moment_structure(I3322_SCENARIO, "1+AB")


def _solve(ms, C, off, st, mask=None, dtype=jnp.float64):
    jax.config.update("jax_enable_x64", True)
    s = BatchedADMM(ms, st, dtype=dtype, masked=mask is not None)
    res, cert, _ = s.solve_certify(C, off, mask=mask)
    return res, cert


def test_restrict_reproduces_level():
    m = level_mask(L2, "1+AB")
    assert list(np.flatnonzero(m)) == [0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 14, 15, 16, 19, 20, 21]
    R = restrict(L2, m)
    assert R.words == AB.words and np.array_equal(R.cls, AB.cls)
    want = level_mask(L2, "1") | (np.arange(28) == 9)
    assert np.array_equal(mask_from_words(L2, "1", [L2.words[9]]), want)
    assert np.array_equal(mask_from_words(L2, "1", [9]), want)
    with pytest.raises(ValueError):
        check_masks(L2, np.zeros((1, 28), bool))


def test_all_ones_mask_matches_unmasked():
    C, off = objective_matrices(L2, random_batch(I3322_SCENARIO, 12, seed_base=3))
    st = ADMMSettings(tol=1e-6, slots=8)
    r0, c0 = _solve(L2, C, off, st)
    r1, c1 = _solve(L2, C, off, st, mask=np.ones((12, 28), bool))
    assert np.array_equal(r0.iters, r1.iters)
    assert np.allclose(r0.X, r1.X, rtol=0, atol=1e-12)
    assert np.allclose(c0["bound"], c1["bound"], rtol=0, atol=1e-10)


def test_level_mask_matches_level_solver():
    """1+AB rows inside the L2 template, in a batch mixed with full-L2 instances."""
    cg = random_batch(I3322_SCENARIO, 16, seed_base=7)
    C2, off = objective_matrices(L2, cg)
    Cab, _ = objective_matrices(AB, cg)
    st = ADMMSettings(tol=1e-8, slots=8, max_iter=50000)
    mask = np.ones((16, 28), bool)
    mask[::2] = level_mask(L2, "1+AB")              # even instances: 1+AB, odd: full L2
    rm, cm = _solve(L2, C2, off, st, mask=mask)
    ra, ca = _solve(AB, Cab, off, st)
    r2, c2 = _solve(L2, C2, off, st)
    ev, od = np.arange(0, 16, 2), np.arange(1, 16, 2)
    assert np.allclose(cm["bound"][ev], ca["bound"][ev], atol=2e-5)
    assert np.allclose(cm["bound"][od], c2["bound"][od], atol=2e-5)
    assert np.allclose(rm.primal_value[ev], ra.primal_value[ev], atol=2e-5)


def test_masked_certificates_valid_vs_reference():
    cvxpy = pytest.importorskip("cvxpy")
    from batchnpa.solvers.reference import solve_one
    rng = np.random.default_rng(0)
    B = 10
    cg = random_batch(I3322_SCENARIO, B, seed_base=21)
    C, off = objective_matrices(L2, cg)
    mask = np.zeros((B, 28), bool)
    mask[:, :7] = True
    for b in range(B):
        mask[b, 7 + rng.choice(21, size=rng.integers(0, 22), replace=False)] = True
    st = ADMMSettings(tol=1e-5, slots=4)
    res, cert = _solve(L2, C, off, st, mask=mask, dtype=jnp.float32)
    for b in range(B):
        R = restrict(L2, mask[b])
        Cr, offr = objective_matrices(R, cg[b:b + 1])
        ref, _ = solve_one(R, Cr[0], float(offr[0]), "CLARABEL", tol_gap_rel=1e-9, tol_feas=1e-9)
        assert cert["bound"][b] >= ref - 1e-6, (b, cert["bound"][b], ref)
        assert cert["bound"][b] - ref < 5e-3


def test_masks_survive_compaction_and_eviction():
    """Few slots, many instances, forced eviction to the eigh rescue: every instance must
    still be certified for its own row set (compare with per-mask solves)."""
    cg = random_batch(I3322_SCENARIO, 24, seed_base=5)
    C, off = objective_matrices(L2, cg)
    rng = np.random.default_rng(1)
    mask = np.zeros((24, 28), bool)
    mask[:, :7] = True
    for b in range(24):
        mask[b, 7 + rng.choice(21, size=rng.integers(0, 22), replace=False)] = True
    tight = ADMMSettings(tol=1e-8, slots=24, max_iter=50000)
    _, ref = _solve(L2, C, off, tight, mask=mask)
    st = ADMMSettings(tol=1e-8, slots=4, max_iter=50000, psd_projection="poly-single",
                      fallback_after=200)          # evict early, finish with eigh
    res, cert = _solve(L2, C, off, st, mask=mask)
    assert res.meta["evicted"] > 0
    assert np.allclose(cert["bound"], ref["bound"], atol=5e-5)
    big = certify_batch(L2, C, off, res.dual_matrix, mask=mask)["bound"]
    assert np.allclose(big, cert["bound"], atol=1e-9)
