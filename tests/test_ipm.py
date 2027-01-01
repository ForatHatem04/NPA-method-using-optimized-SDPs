"""The batched interior-point solver and the proven lower bounds."""
import numpy as np
import pytest

from batchnpa.builder import (CGLMP3_SCENARIO, CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure,
                              cglmp, chsh, i3322, level_mask, masks_from_bits, objective_matrices,
                              random_batch)
from batchnpa.builder.objectives import cg_group_map
from batchnpa.certify import certify_batch, certify_lower
from batchnpa.solvers.ipm import BatchedIPM

mp = pytest.importorskip("mpmath")


def intervals(ms, cg, tol=1e-9, mask=None, **kw):
    cg = np.atleast_2d(cg)
    C, off = objective_matrices(ms, cg)
    s = BatchedIPM(ms, tol, **kw)
    r = s.solve(C, off, mask)
    up = certify_batch(ms, C, off, r.Y, mask=mask)["bound"]
    lo = certify_lower(ms, cg @ cg_group_map(ms), off, r.y, s.G0, s.mu0, mask)
    return lo, up, r


@pytest.mark.parametrize("sc,level,cg,value", [
    (CHSH_SCENARIO, "1", chsh(), 2 * np.sqrt(2)), (I3322_SCENARIO, "1", i3322(), 0.375),
    (I3322_SCENARIO, "1+AB", i3322(), 0.2514709), (I3322_SCENARIO, "2", i3322(), 0.25093972)])
def test_known_values(sc, level, cg, value):
    lo, up, _ = intervals(build_moment_structure(sc, level), cg)
    assert lo[0] - 5e-8 <= value <= up[0] + 5e-8 and up[0] - lo[0] < 1e-6


def test_random_batch_is_two_sided_and_has_no_tail():
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = random_batch(I3322_SCENARIO, 100, seed_base=7)
    lo, up, r = intervals(ms, cg)
    assert (lo <= up).all() and (up - lo).max() < 1e-6 and r.iters.max() <= 30
    one = intervals(ms, cg[37:38])                         # results do not depend on the batch
    assert one[0][0] <= up[37] and lo[37] <= one[1][0] and abs(one[1][0] - up[37]) < 1e-8


def test_masks_match_the_standalone_level():
    big, small = build_moment_structure(I3322_SCENARIO, "2"), build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = np.concatenate([i3322()[None], random_batch(I3322_SCENARIO, 8, seed_base=3)])
    mixed = np.stack([level_mask(big, ["1", "1+AB", "2"][k % 3]) for k in range(9)])
    lo, up, _ = intervals(big, cg, mask=mixed)
    assert (lo <= up).all() and (up - lo).max() < 1e-6
    l2, u2, _ = intervals(small, cg)
    assert (lo[1::3] <= u2[1::3]).all() and (l2[1::3] <= up[1::3]).all()


def test_badly_centred_instance_converges():
    """This row set lost centrality with a fixed 0.98 step and ended 1.7e-4 wide."""
    ms = build_moment_structure(I3322_SCENARIO, "2")
    lo, up, r = intervals(ms, i3322(), 1e-10, masks_from_bits(ms, [2072575]))
    assert up[0] - lo[0] < 1e-6 and r.iters[0] < 25


def test_blocks_of_different_moment_counts():
    """Row sets of equal size with different numbers of moments share one block."""
    ms = build_moment_structure(I3322_SCENARIO, "2")
    rng = np.random.default_rng(0)
    bits = [sum(1 << int(j) for j in rng.choice(21, 5, replace=False)) for _ in range(20)]
    M = masks_from_bits(ms, bits)
    cg = np.tile(i3322(), (20, 1))
    lo, up, _ = intervals(ms, cg, mask=M)
    for k in range(0, 20, 5):
        a, b, _ = intervals(ms, cg[:1], mask=M[k:k + 1])
        assert a[0] <= up[k] and lo[k] <= b[0]
    assert (up - lo).max() < 1e-6


def test_lower_bound_is_valid_for_any_moments():
    """Garbage, slightly infeasible and non-finite moments never give a bound above the value,
    and the reported point is PSD in 50-digit arithmetic."""
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = i3322()
    C, off = objective_matrices(ms, cg)
    s = BatchedIPM(ms, 1e-9)
    y = s.solve(C, off).y[0]
    rng = np.random.default_rng(1)
    Y = np.stack([y, y + 1e-7 * rng.standard_normal(ms.G), y + rng.standard_normal(ms.G),
                  np.full(ms.G, np.nan)])
    lo = certify_lower(ms, cg @ cg_group_map(ms), off, Y, s.G0, s.mu0)
    assert (lo <= 0.25147091).all() and lo[0] > 0.2514708 and lo[1] > 0.2514 and np.isfinite(lo).all()
    X = np.where(ms.fixed_mask, ms.fixed_vals, y)[ms.cls]
    with mp.workdps(50):
        assert min(mp.eigsy(mp.matrix(X.tolist()), eigvals_only=True)) > 0


def test_objective_outside_the_mask_is_rejected():
    ms = build_moment_structure(I3322_SCENARIO, "1")
    C, off = objective_matrices(ms, i3322())
    m = np.ones((1, 7), bool)
    m[0, 1] = False
    with pytest.raises(ValueError):
        BatchedIPM(ms).solve(C, off, m)


def test_cglmp3_more_outcomes():
    ms = build_moment_structure(CGLMP3_SCENARIO, "1+AB")
    lo, up, _ = intervals(ms, cglmp(3))
    assert lo[0] - 1e-7 <= 1 + np.sqrt(11 / 3) <= up[0] + 1e-7 and up[0] - lo[0] < 1e-5


def test_size_classes_cover_all_groups_with_little_padding():
    from batchnpa.solvers.ipm_jax import _size_classes
    for level in ("1", "1+AB", "2", "1+AB+AAB+ABB"):
        ms = build_moment_structure(I3322_SCENARIO, level)
        size = np.sort(ms.counts[~ms.fixed_mask])
        c = _size_classes(size)
        assert c[0][0] == 0 and c[-1][1] == len(size) and all(p[1] == q[0] for p, q in zip(c, c[1:]))
        assert sum((b - a) * size[b - 1] for a, b in c) <= 1.15 * size.sum()
    assert _size_classes(np.array([3])) == [(0, 1)]


def test_jax_backend_matches():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from batchnpa.solvers.ipm_jax import BatchedIPMJax
    ms = build_moment_structure(I3322_SCENARIO, "2")
    cg = np.concatenate([i3322()[None], random_batch(I3322_SCENARIO, 8, seed_base=3)])
    M = np.stack([level_mask(ms, ["2", "1+AB", "1"][k % 3]) for k in range(9)])
    C, off = objective_matrices(ms, cg)
    for mask, gap in ((None, 0.0), (M, 0.0), (None, 1e-2), (M, 1e-2)):      # FP64 only, FP32 first
        s = BatchedIPMJax(ms, 1e-9, batch=4, single_gap=gap)            # last call padded
        r = s.solve(C, off, mask)
        assert (r.meta["iters_fp32"] > 0).all() == (gap > 0)
        up = certify_batch(ms, C, off, r.Y, mask=mask)["bound"]
        lo = certify_lower(ms, cg @ cg_group_map(ms), off, r.y, s.G0, s.mu0, mask)
        a, b, q = intervals(ms, cg, mask=mask)
        assert (lo <= up).all() and (up - lo).max() < 1e-6
        assert (np.maximum(lo, a) <= np.minimum(up, b)).all()
        assert np.abs(r.iters - q.iters).max() <= 3


def test_jax_backend_is_robust_and_stops_at_a_target():
    """300 random instances all converge (a truncated Lanczos step rule lost about 1 %), and a
    target ends an instance early with a valid proof."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from batchnpa.builder import deterministic_points
    from batchnpa.solvers.ipm_jax import BatchedIPMJax
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = random_batch(I3322_SCENARIO, 300, seed_base=1)
    C, off = objective_matrices(ms, cg)
    for gap in (0.0, 1e-2):
        s = BatchedIPMJax(ms, 1e-8, single_gap=gap)
        r = s.solve(C, off)
        up = certify_batch(ms, C, off, r.Y)["bound"]
        lo = certify_lower(ms, cg @ cg_group_map(ms), off, r.y, s.G0, s.mu0)
        assert r.converged.all() and (lo <= up).all() and (up - lo).max() < 1e-5
    v = cg @ deterministic_points(I3322_SCENARIO).T
    target = v.max(1) + 1e-4 * (v.max(1) - v.min(1))
    q = s.solve(C, off, target=target)
    hit = q.meta["target_reached"]
    assert (certify_batch(ms, C, off, q.Y)["bound"][hit] <= target[hit]).all()
    assert hit.mean() > 0.9 and q.iters.sum() < r.iters.sum()
