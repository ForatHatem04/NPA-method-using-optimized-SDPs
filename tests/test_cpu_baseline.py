"""Same-hardware CPU baseline: the reference pool and BatchNPA agree on the same instances.

Uses Clarabel (open source) so it runs without a MOSEK license; skipped if
CVXPY, Clarabel or JAX are missing.
"""
import argparse

import numpy as np
import pytest

pytest.importorskip("cvxpy")
pytest.importorskip("clarabel")
pytest.importorskip("jax")

from batchnpa.bench.cpu_baseline import _case, _instances, run_batchnpa, run_reference  # noqa: E402


@pytest.mark.parametrize("spec", ["chsh:1", "i3322:1"])
def test_reference_pool_and_batchnpa_agree(spec):
    name, sc, level = _case(spec)
    ms, C, off = _instances(sc, level, batch=6, seed=7)

    ref = run_reference(ms, C, off, cores=2, solver="CLARABEL", ref_tol=1e-8, chunk=2)
    assert ref["workers_seen"] >= 1
    assert ref["ok"].all()

    args = argparse.Namespace(tol=1e-6, max_iter=20000, check_every=10, compact_div=0,
                              dtype="float32", repeats=1, fallback_after=10000,
                              rescue="eigh")
    npa = run_batchnpa(ms, C, off, cores=1, args=args)
    assert npa["cert_ok"].all()
    excess = npa["bounds"] - ref["values"]
    assert (excess > -1e-6).all()   # certified bounds never undercut the optimum
    assert np.median(excess) < 1e-3


def test_unknown_case_is_rejected():
    with pytest.raises(SystemExit):
        _case("chsh:7")
