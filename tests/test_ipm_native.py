"""The native interior-point kernel against the NumPy version, and its shared start."""
import numpy as np
import pytest

from batchnpa import native
from batchnpa.builder import (CGLMP3_SCENARIO, CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure,
                              cglmp, chsh, deterministic_points, i3322, level_mask, masks_from_bits,
                              objective_matrices, random_batch)
from batchnpa.builder.objectives import cg_group_map
from batchnpa.certify import certify_interval
from batchnpa.solvers.ipm import BatchedIPM

pytestmark = pytest.mark.skipif(not native.available(), reason="no C compiler")


def solve(ms, cg, tol=1e-9, mask=None, target=None, **kw):
    from batchnpa.solvers.ipm_native import NativeIPM
    cg = np.atleast_2d(cg)
    C, off = objective_matrices(ms, cg)
    s = NativeIPM(ms, tol, **kw)
    r = s.solve(C, off, mask, target)
    lo, up = certify_interval(ms, C, cg @ cg_group_map(ms), off, r.y, r.Y, s.G0, s.mu0, mask)
    return lo, up, r, s


@pytest.mark.parametrize("sc,level,cg,value", [
    (CHSH_SCENARIO, "1", chsh(), 2 * np.sqrt(2)), (I3322_SCENARIO, "1", i3322(), 0.375),
    (I3322_SCENARIO, "1+AB", i3322(), 0.2514709), (I3322_SCENARIO, "2", i3322(), 0.25093972),
    (I3322_SCENARIO, "3", i3322(), 0.25087556), (CGLMP3_SCENARIO, "1+AB", cglmp(3), 1 + np.sqrt(11 / 3))])
def test_known_values(sc, level, cg, value):
    lo, up, r, _ = solve(build_moment_structure(sc, level), cg)
    assert lo[0] - 1e-7 <= value <= up[0] + 1e-7 and up[0] - lo[0] < 1e-5


@pytest.mark.parametrize("level", ["1", "1+AB", "2"])
def test_agrees_with_numpy_and_does_not_depend_on_threads(level):
    ms = build_moment_structure(I3322_SCENARIO, level)
    cg = random_batch(I3322_SCENARIO, 60, seed_base=21)
    lo, up, r, _ = solve(ms, cg, threads=1)
    _, up4, r4, _ = solve(ms, cg, threads=4)
    assert np.array_equal(r.y, r4.y) and np.array_equal(r.Y, r4.Y) and np.array_equal(up, up4)
    assert (lo <= up).all() and (up - lo).max() < 1e-6 and r.iters.max() <= 20
    C, off = objective_matrices(ms, cg)
    s = BatchedIPM(ms, 1e-9)
    q = s.solve(C, off)
    a, b = certify_interval(ms, C, cg @ cg_group_map(ms), off, q.y, q.Y, s.G0, s.mu0)
    assert (np.maximum(lo, a) <= np.minimum(up, b)).all()


def test_shared_start_is_dual_feasible():
    """At the analytic center <F_k, X^-1> = 0, so every iterate satisfies <F_k, Z> = -w_k."""
    from batchnpa.certify.bounds import group_sums
    ms = build_moment_structure(I3322_SCENARIO, "2")
    cg = random_batch(I3322_SCENARIO, 10, seed_base=2)
    for it in (0, 1, 3):                            # stop after a few iterations
        _, up, r, s = solve(ms, cg, max_iter=it, single_gap=0)
        res = group_sums(ms, -r.Y) + cg @ cg_group_map(ms)
        assert np.abs(res[:, ~ms.fixed_mask]).max() < 1e-9 and np.linalg.eigvalsh(r.Y).max() < 0
        assert np.isfinite(up).all()
    assert s.center_residual < 1e-10


def test_target_stops_early_with_a_valid_proof():
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = random_batch(I3322_SCENARIO, 200, seed_base=5)
    v = cg @ deterministic_points(I3322_SCENARIO).T
    target = v.max(1) + 1e-4 * (v.max(1) - v.min(1))
    lo, up, full, _ = solve(ms, cg)
    lo2, up2, r, _ = solve(ms, cg, target=target)
    hit = r.meta["target_reached"]
    assert (up2[hit] <= target[hit]).all() and (up2 >= lo).all()
    assert np.array_equal(hit, up <= target) and hit.mean() > 0.9
    assert r.iters.sum() < 0.8 * full.iters.sum()


def test_masks():
    big, small = build_moment_structure(I3322_SCENARIO, "2"), build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = np.concatenate([i3322()[None], random_batch(I3322_SCENARIO, 8, seed_base=3)])
    M = np.stack([level_mask(big, ["1", "1+AB", "2"][k % 3]) for k in range(9)])
    lo, up, _, _ = solve(big, cg, mask=M)
    l2, u2, _, _ = solve(small, cg)
    assert (lo <= up).all() and (up - lo).max() < 1e-6
    assert (np.maximum(lo, l2)[1::3] <= np.minimum(up, u2)[1::3]).all()
    rng = np.random.default_rng(0)
    bits = [sum(1 << int(j) for j in rng.choice(21, rng.integers(0, 22), replace=False)) for _ in range(60)]
    M = masks_from_bits(big, bits + [2072575])
    lo, up, r, _ = solve(big, np.tile(i3322(), (61, 1)), mask=M)
    assert (up - lo).max() < 1e-6 and r.iters.max() < 25
    bad = np.ones((1, 28), bool)
    bad[0, 1] = bad[0, 7:] = False
    with pytest.raises(ValueError):
        solve(big, i3322(), mask=bad)


def test_bad_objectives_are_isolated():
    from batchnpa.solvers.ipm_native import NativeIPM
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = random_batch(I3322_SCENARIO, 6, seed_base=8)
    w = cg @ cg_group_map(ms)
    w[2] = np.nan
    w[4] = 0.0
    r = NativeIPM(ms).solve_groups(w)
    assert not r.converged[2] and r.converged[[0, 1, 3, 4, 5]].all()
    assert abs(r.value[4]) < 1e-12


def test_fallback_without_a_compiler(monkeypatch):
    from batchnpa.solvers import ipm_native
    monkeypatch.setattr(ipm_native, "library", lambda: None)
    ms = build_moment_structure(CHSH_SCENARIO, "1")
    s = ipm_native.make_ipm(ms, 1e-9, threads=2)
    C, off = objective_matrices(ms, chsh())
    assert isinstance(s, BatchedIPM) and abs(s.solve(C, off).value[0] - 2 * np.sqrt(2)) < 1e-6
    with pytest.raises(RuntimeError):
        ipm_native.NativeIPM(ms)


@pytest.mark.parametrize("level", ["1+AB", "2", "1+AB+AAB+ABB"])
def test_mixed_precision_reaches_the_fp64_result(level):
    ms = build_moment_structure(I3322_SCENARIO, level)
    cg = random_batch(I3322_SCENARIO, 60 if ms.n < 50 else 8, seed_base=31)
    lo, up, r, _ = solve(ms, cg, 1e-8, single_gap=1e-2)
    l2, u2, q, _ = solve(ms, cg, 1e-8, single_gap=0)
    assert r.meta["iters_fp32"].min() >= 2 and q.meta["iters_fp32"].max() == 0
    assert (up - lo).max() < 1e-6 and (np.maximum(lo, l2) <= np.minimum(up, u2)).all()
    v = cg @ deterministic_points(I3322_SCENARIO).T
    target = v.max(1) + 1e-4 * (v.max(1) - v.min(1))
    _, u, t, _ = solve(ms, cg, target=target)
    hit = t.meta["target_reached"]
    assert np.array_equal(hit, up <= target) and (u[hit] <= target[hit]).all()


def test_row_order_does_not_change_the_answer():
    """The Schur matrix is built from trailing blocks that depend on the row order; any order must
    give the same iterates up to rounding, with and without masks."""
    from batchnpa.solvers.ipm_native import NativeIPM
    ms = build_moment_structure(I3322_SCENARIO, "2")
    cg = random_batch(I3322_SCENARIO, 40, seed_base=11)
    C, off = objective_matrices(ms, cg)
    s = NativeIPM(ms, 1e-9)
    assert sorted(s.order) == list(range(ms.n))
    rng = np.random.default_rng(0)
    M = np.stack([level_mask(ms, ["2", "1+AB", "1"][k % 3]) for k in range(40)])
    for mask in (None, M):
        s.order = np.arange(ms.n, dtype=np.int32)
        ref = s.solve(C, off, mask)
        for _ in range(3):
            s.order = rng.permutation(ms.n).astype(np.int32)
            r = s.solve(C, off, mask)
            assert r.converged.all() and np.abs(r.value - ref.value).max() < 1e-7
