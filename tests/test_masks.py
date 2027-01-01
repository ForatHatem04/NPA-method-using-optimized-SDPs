"""Masked heterogeneous batches: one template, a row set per instance."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from batchnpa.builder import (I3322_SCENARIO, build_moment_structure, candidate_rows,  # noqa: E402
                              i3322, level_mask, mask_from_words, masks_from_bits,
                              objective_matrices, random_batch, suffix_closed)
from batchnpa.certify import certify_batch  # noqa: E402
from batchnpa.solvers import ADMMSettings  # noqa: E402
from batchnpa.solvers.admm_jax import BatchedADMM  # noqa: E402

SC = I3322_SCENARIO


@pytest.fixture(scope="module")
def l2():
    return build_moment_structure(SC, "2")


@pytest.fixture(scope="module")
def cg():
    return np.concatenate([i3322()[None], random_batch(SC, 11, seed_base=4)])


def test_level_masks_are_leading_blocks(l2):
    assert level_mask(l2, "1").sum() == 7 and level_mask(l2, "1+AB").sum() == 16
    assert level_mask(l2, "1+AB")[:16].all() and level_mask(l2, "2").all()
    assert len(candidate_rows(l2)) == 21
    A = lambda x: (0, x, 0)
    B = lambda y: (1, y, 0)
    m = mask_from_words(l2, "1", [(A(0), B(2)), (A(1), A(0))])
    assert m.sum() == 9 and l2.words[np.flatnonzero(m)[7]] == (A(0), B(2))
    with pytest.raises(KeyError):
        mask_from_words(l2, "1", [(A(0), A(1), A(0))])


def test_bits_and_suffix_closure(l2):
    M = masks_from_bits(l2, [0, 1, (1 << 21) - 1, 1 << 20])
    assert M.sum(1).tolist() == [7, 8, 28, 8]
    assert suffix_closed(l2, M).all()
    bad = M[1].copy()
    bad[l2.words.index(((0, 0, 0),))] = False      # drop A_0 and B_0 but keep A_0 B_0
    bad[l2.words.index(((1, 0, 0),))] = False
    assert not suffix_closed(l2, bad)[0]


@pytest.mark.parametrize("average", ["inside", "all"])
def test_full_mask_equals_the_unmasked_solver(l2, cg, average):
    C, off = objective_matrices(l2, cg)
    st = ADMMSettings(tol=1e-6, slots=6, max_iter=3000, fallback_after=None, mask_average=average)
    a, ca, _ = BatchedADMM(l2, st, dtype=jnp.float64).solve_certify(C, off)
    b, cb, _ = BatchedADMM(l2, st, dtype=jnp.float64).solve_certify(
        C, off, mask=np.ones((len(cg), l2.n), bool))
    assert np.array_equal(a.iters, b.iters)
    assert np.abs(a.X - b.X).max() < 1e-9
    assert np.abs(ca["bound"] - cb["bound"]).max() < 1e-9


def test_mask_reproduces_the_standalone_solver(l2, cg):
    """The 1+AB mask inside the level-2 template runs the 1+AB solver's own iterates."""
    small = build_moment_structure(SC, "1+AB")
    st = ADMMSettings(tol=1e-7, slots=6, fallback_after=None)
    Cs, off = objective_matrices(small, cg)
    Cb, _ = objective_matrices(l2, cg)
    a, ca, _ = BatchedADMM(small, st, dtype=jnp.float64).solve_certify(Cs, off)
    m = np.tile(level_mask(l2, "1+AB"), (len(cg), 1))
    b, cb, _ = BatchedADMM(l2, st, dtype=jnp.float64).solve_certify(Cb, off, mask=m)
    assert np.array_equal(a.iters, b.iters)
    assert np.abs(a.X - b.X[:, :16, :16]).max() < 1e-8
    assert np.abs(b.U[:, 16:]).max() == 0
    assert np.abs(ca["bound"] - cb["bound"]).max() < 1e-9


@pytest.mark.parametrize("proj,average", [("eigh", "all"), ("poly-single", "inside"),
                                          ("poly-single", "all")])
def test_mixed_masks_against_standalone(l2, cg, proj, average):
    """Levels 1, 1+AB and 2 in one batch, with compaction and tail re-packing: every
    instance is certified above, and close to, the optimum of its own level."""
    names = ["1", "1+AB", "2"]
    lvl = np.arange(len(cg)) % 3
    ref = np.zeros(len(cg))
    tol = 2e-6
    for j, nm in enumerate(names):
        ms = build_moment_structure(SC, nm)
        C, off = objective_matrices(ms, cg[lvl == j])
        r = BatchedADMM(ms, ADMMSettings(tol=1e-8, max_iter=50000), dtype=jnp.float64).solve(C, off)
        ref[lvl == j] = r.primal_value
    masks = np.stack([level_mask(l2, names[j]) for j in lvl])
    C, off = objective_matrices(l2, cg)
    st = ADMMSettings(tol=1e-7, slots=4, psd_projection=proj, mask_average=average, max_iter=50000,
                      repack_min_slots=1)
    res, cert, _ = BatchedADMM(l2, st, dtype=jnp.float64).solve_certify(C, off, mask=masks)
    scale = 1 + np.abs(ref)
    assert (cert["bound"] >= ref - tol * scale).all()
    assert (cert["bound"] <= ref + 1e-4 * scale).all()
    again = certify_batch(l2, C, off, res.dual_matrix, mask=masks)
    assert np.allclose(again["bound"], cert["bound"], rtol=0, atol=1e-12)


def test_mask_argument_is_checked(l2, cg):
    C, off = objective_matrices(l2, cg)
    s = BatchedADMM(l2, ADMMSettings(), dtype=jnp.float64)
    with pytest.raises(ValueError):
        s.solve(C, off, mask=np.ones((3, 28), bool))
    m = np.ones((len(cg), 28), bool)
    m[2, 1] = m[2, 7:] = False                     # drops <A_0 B_y>'s only entries
    with pytest.raises(ValueError):
        s.solve(C, off, mask=m)


def test_lifted_state_keeps_the_certificate_and_saves_iterations(l2, cg):
    from batchnpa.solvers.admm_jax import lift_state
    small = build_moment_structure(SC, "1+AB")
    Cs, off = objective_matrices(small, cg)
    Cb, _ = objective_matrices(l2, cg)
    st = ADMMSettings(tol=1e-7, fallback_after=None, max_iter=30000)
    r = BatchedADMM(small, st, dtype=jnp.float64).solve(Cs, off)
    low = certify_batch(small, Cs, off, r.dual_matrix)["bound"]
    init = lift_state(small, l2, r, np.arange(3, 9))
    up = certify_batch(l2, Cb[3:9], off[3:9], init["Y"])["bound"]
    # n * max(0, lambda_max) grows with the matrix size, so equality holds up to that term
    assert np.abs(up - low[3:9]).max() < 1e-5
    big = BatchedADMM(l2, st, dtype=jnp.float64)
    cold, c0, _ = big.solve_certify(Cb[3:9], off[3:9])
    warm, c1, _ = big.solve_certify(Cb[3:9], off[3:9], init=init)
    assert np.abs(c0["bound"] - c1["bound"]).max() < 1e-4
    assert warm.iters.sum() < cold.iters.sum()
