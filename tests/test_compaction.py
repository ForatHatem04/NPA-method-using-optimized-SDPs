"""Compaction, per-instance rho schedule, and the eigh fallback (JAX backend)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from batchnpa.builder import (I3322_SCENARIO, build_moment_structure, objective_matrices,  # noqa: E402
                              random_batch)
from batchnpa.certify import certify_batch  # noqa: E402
from batchnpa.solvers import ADMMSettings, admm_numpy  # noqa: E402
from batchnpa.solvers.admm_jax import BatchedADMM, adapt_points  # noqa: E402


@pytest.fixture(scope="module")
def problem():
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(I3322_SCENARIO, 24, seed_base=7))
    return ms, C, off


def test_adapt_points_double():
    assert list(adapt_points(50, 2.0, 2000)) == [50, 150, 350, 750, 1550]


def test_jax_iterations_match_numpy(problem):
    ms, C, off = problem
    st = ADMMSettings(tol=1e-6)
    rn = admm_numpy.solve(ms, C, off, st)
    rj = BatchedADMM(ms, st, dtype=jnp.float64).solve(C, off)
    assert np.array_equal(rn.iters, rj.iters)
    assert np.allclose(rn.primal_value, rj.primal_value, atol=1e-9)


def test_compaction_matches_masking(problem):
    ms, C, off = problem
    mask = BatchedADMM(ms, ADMMSettings(tol=1e-6), dtype=jnp.float64).solve(C, off)
    comp = BatchedADMM(ms, ADMMSettings(tol=1e-6, slots=8, refill_frac=0.25),
                       dtype=jnp.float64).solve(C, off)
    assert comp.meta["slots"] == 8 and comp.meta["refills"] > 0
    assert np.array_equal(mask.iters, comp.iters)
    assert np.allclose(mask.primal_value, comp.primal_value, atol=1e-9)
    assert comp.converged.all()


def test_fallback_rescues_with_eigh(problem):
    ms, C, off = problem
    # Tight reference: an approximate ADMM primal can overshoot the optimum by ~tol.
    ref = BatchedADMM(ms, ADMMSettings(tol=1e-11, max_iter=100000), dtype=jnp.float64).solve(C, off)
    # Force every unconverged poly instance to be evicted after 100 iterations.
    st = ADMMSettings(tol=1e-6, psd_projection="poly-single", fallback_after=100, slots=8)
    res = BatchedADMM(ms, st, dtype=jnp.float64).solve(C, off)
    assert res.meta["evicted"] > 0
    assert res.converged.all()
    assert np.all(res.iters[res.iters > 100] > 100)
    bound = certify_batch(ms, C, off, res.dual_matrix)["bound"]
    assert np.all(bound >= ref.primal_value - 1e-6)
    assert np.all(bound - ref.primal_value < 1e-3)


def test_solve_certify_pipelined_matches_sequential(problem):
    ms, C, off = problem
    for st in (ADMMSettings(tol=1e-6, slots=8, refill_frac=0.25),
               ADMMSettings(tol=1e-6, slots=8, psd_projection="poly-single", fallback_after=100)):
        solver = BatchedADMM(ms, st, dtype=jnp.float64)
        res, cert, timing = solver.solve_certify(C, off, workers=3)
        seq = certify_batch(ms, C, off, res.dual_matrix)["bound"]
        assert timing["jobs"] >= 2 and not np.isnan(cert["bound"]).any()
        assert np.allclose(cert["bound"], seq, rtol=0, atol=1e-12)


def test_stall_detection_evicts_only_stalled(problem):
    """With the FP16 filter ADMM stalls at ~5e-3 > tol: every instance must be evicted by
    stall detection (not by the hard cap) and then converge with eigh."""
    ms, C, off = problem
    st = ADMMSettings(tol=1e-6, psd_projection="poly-half", poly_dtype="float16", slots=8,
                      fallback_after=50000, stall_window=500, stall_min_iters=500, max_iter=60000)
    res = BatchedADMM(ms, st, dtype=jnp.float32).solve(C, off)
    assert res.meta["evicted"] == len(C)
    assert np.all(res.iters < 50000)        # evicted by stall detection, not the cap
    # healthy single-precision instances are NOT evicted at the benchmark tolerance
    # (at 1e-6 the filter is near its own accuracy floor, ~1.2e-6, and stalling is real)
    ok = BatchedADMM(ms, ADMMSettings(tol=1e-5, psd_projection="poly-single", slots=8),
                     dtype=jnp.float64).solve(C, off)
    assert ok.meta["evicted"] <= 2 and ok.converged.all()


def test_tail_repacking_matches_masking(problem):
    ms, C, off = problem
    mask = BatchedADMM(ms, ADMMSettings(tol=1e-6, repack=False), dtype=jnp.float64).solve(C, off)
    st = ADMMSettings(tol=1e-6, slots=16, refill_frac=0.25, repack_frac=0.5, repack_min_slots=2)
    solver = BatchedADMM(ms, st, dtype=jnp.float64)
    solver.warmup(len(C))
    rp, cert, _ = solver.solve_certify(C, off, workers=2)
    assert rp.meta["repacks"] > 0
    assert rp.compile_time == 0.0              # tail sizes were precompiled by warmup
    assert np.array_equal(mask.iters, rp.iters)
    assert np.allclose(mask.primal_value, rp.primal_value, atol=1e-9)
    seq = certify_batch(ms, C, off, rp.dual_matrix)["bound"]
    assert np.allclose(cert["bound"], seq, rtol=0, atol=1e-12)


def test_eigh_eviction_changes_scheduling_only(problem):
    """Eviction applies to eigh too (parity with the polynomial projections). The eigh
    rescue continues from the evicted state, so the iterates must not change."""
    ms, C, off = problem
    base = BatchedADMM(ms, ADMMSettings(tol=1e-6, slots=8, fallback_after=None),
                       dtype=jnp.float64).solve(C, off)
    ev = BatchedADMM(ms, ADMMSettings(tol=1e-6, slots=8, fallback_after=200),
                     dtype=jnp.float64).solve(C, off)
    assert base.meta["evicted"] == 0 and ev.meta["evicted"] > 0
    assert ev.meta["rescue"] == "eigh"
    assert np.array_equal(base.iters, ev.iters)
    assert np.allclose(base.primal_value, ev.primal_value, atol=1e-9)


def test_interior_point_rescue_certifies_tail(problem):
    """CPU tail fix: evicted instances are solved by interior-point worker processes,
    overlapped with the batch, and their duals are certified like any other."""
    pytest.importorskip("cvxpy")
    pytest.importorskip("clarabel")
    ms, C, off = problem
    ref = BatchedADMM(ms, ADMMSettings(tol=1e-11, max_iter=100000), dtype=jnp.float64).solve(C, off)
    st = ADMMSettings(tol=1e-6, slots=8, fallback_after=100, rescue="CLARABEL", rescue_workers=2)
    solver = BatchedADMM(ms, st, dtype=jnp.float64)
    try:
        res, cert, timing = solver.solve_certify(C, off, workers=2)
    finally:
        solver.close()
    assert res.meta["evicted"] > 0 and res.meta["rescue"] == "CLARABEL"
    assert res.meta["rescue_failed"] == 0
    assert res.converged.all()
    seq = certify_batch(ms, C, off, res.dual_matrix)["bound"]
    assert np.all(cert["bound"] >= ref.primal_value - 1e-6)      # never below the optimum
    assert np.all(cert["bound"] - ref.primal_value < 1e-3)
    assert np.all(seq >= ref.primal_value - 1e-6)
    rescued = res.iters >= 100
    # interior-point duals are tighter than ADMM's at tol 1e-6
    assert np.all(cert["bound"][rescued] - ref.primal_value[rescued] < 1e-5)


def test_early_stop_keeps_the_certificate_that_stopped_it():
    """An instance stopped because its certified bound met the target reports a bound that
    meets the target, although its final state is a later iterate."""
    from batchnpa.builder import I3322_SCENARIO, correlator_marginal_batch, deterministic_points
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = correlator_marginal_batch(I3322_SCENARIO, 128, 0.25)
    v = cg @ deterministic_points(I3322_SCENARIO).T
    target = v.max(1) + 1e-4 * (v.max(1) - v.min(1))
    C, off = objective_matrices(ms, cg)
    st = ADMMSettings(tol=1e-6, max_iter=3000, cert_every=100, fallback_after=None, slots=32)
    res, cert, _ = BatchedADMM(ms, st, dtype=jnp.float64).solve_certify(C, off, target=target)
    assert res.stopped_early.sum() > 20
    assert (cert["bound"][res.stopped_early] <= target[res.stopped_early]).all()
