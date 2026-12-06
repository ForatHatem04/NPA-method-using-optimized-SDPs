"""Additional tests for objectives.py edge cases and device configuration."""
import os
import subprocess
import sys

import numpy as np
import pytest

from batchnpa.builder import (
    CGLMP3_SCENARIO,
    CHSH_SCENARIO,
    I3322_SCENARIO,
    Scenario,
    build_moment_structure,
    chsh,
    correlator_marginal_batch,
    cglmp,
    deterministic_points,
    family_batch,
    full_to_cg,
    i3322,
    local_bound,
    objective_matrices,
    random_batch,
)
from batchnpa.builder.objectives import full_to_cg_batch


# ---------------------------------------------------------------------------
# deterministic_points / local_bound
# ---------------------------------------------------------------------------


def test_deterministic_points_shape_and_moments():
    sc = CHSH_SCENARIO
    pts = deterministic_points(sc)
    n_det = sc.outputs_a ** sc.inputs_a * sc.outputs_b ** sc.inputs_b
    assert pts.shape == (n_det, sc.n_cg)
    # constant term is always 1
    assert np.all(pts[:, 0] == 1.0)
    # each deterministic point is a valid local strategy (moments in {0,1})
    assert np.all((pts == 0) | (pts == 1))


def test_local_bound_matches_deterministic_max():
    sc = CHSH_SCENARIO
    cg = chsh()
    lb = local_bound(sc, cg)
    pts = deterministic_points(sc)
    expected = (cg @ pts.T).max()
    assert np.isclose(lb[0], expected)
    # CHSH local bound is 2
    assert np.isclose(lb[0], 2.0)


def test_cglmp3_local_bound():
    sc = CGLMP3_SCENARIO
    cg = cglmp(3)
    lb = local_bound(sc, cg)
    # CGLMP3 local bound is 2
    assert np.isclose(lb[0], 2.0)


# ---------------------------------------------------------------------------
# full_to_cg_batch determinism and edge cases
# ---------------------------------------------------------------------------


def test_full_to_cg_batch_empty():
    sc = CHSH_SCENARIO
    empty = np.zeros((0, 2, 2, 2, 2))
    result = full_to_cg_batch(sc, empty)
    assert result.shape == (0, sc.n_cg)

def test_full_to_cg_batch_single_instance():
    sc = CHSH_SCENARIO
    c = np.zeros((1, 2, 2, 2, 2))
    c[0, 0, 0, 0, 0] = 1.0
    result = full_to_cg_batch(sc, c)
    assert result.shape == (1, sc.n_cg)
    assert np.isfinite(result).all()


def test_full_to_cg_batch_matches_full_to_cg():
    sc = I3322_SCENARIO
    shape = (sc.outputs_a, sc.outputs_b, sc.inputs_a, sc.inputs_b)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        c = rng.standard_normal(shape)
        single = full_to_cg(sc, c)
        batched = full_to_cg_batch(sc, c.reshape(1, *shape))[0]
        assert np.allclose(single, batched, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# random_batch determinism
# ---------------------------------------------------------------------------


def test_random_batch_deterministic():
    sc = CHSH_SCENARIO
    shape = (sc.outputs_a, sc.outputs_b, sc.inputs_a, sc.inputs_b)
    a = random_batch(sc, 5, seed_base=42)
    b = random_batch(sc, 5, seed_base=42)
    assert np.array_equal(a, b)


def test_random_batch_different_seeds_different():
    sc = CHSH_SCENARIO
    a = random_batch(sc, 5, seed_base=0)
    b = random_batch(sc, 5, seed_base=1)
    assert not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# family_batch
# ---------------------------------------------------------------------------


def test_family_batch_known_families():
    for name in ("chsh", "i3322", "cglmp3"):
        sc, cg = family_batch(name, 4, seed_base=0)
        assert cg.shape == (4, sc.n_cg)
        assert np.isfinite(cg).all()


def test_family_batch_random():
    sc = Scenario(2, 2, 2, 2)
    sc2, cg = family_batch("random", 8, seed_base=3, scenario=sc)
    assert sc is sc2 or sc == sc2
    assert cg.shape == (8, sc.n_cg)


# ---------------------------------------------------------------------------
# correlator_marginal_batch
# ---------------------------------------------------------------------------


def test_correlator_marginal_batch_binary_only():
    sc = CGLMP3_SCENARIO  # 3 outputs -> not binary
    with pytest.raises(ValueError, match="binary outcomes"):
        correlator_marginal_batch(sc, 4, lam=0.5)


def test_correlator_marginal_batch_shape():
    sc = CHSH_SCENARIO
    cg = correlator_marginal_batch(sc, 6, lam=0.5, seed_base=7)
    assert cg.shape == (6, sc.n_cg)
    assert np.isfinite(cg).all()


# ---------------------------------------------------------------------------
# Device configuration (subprocess to avoid JAX init ordering)
# ---------------------------------------------------------------------------


DEVICE_SCRIPT = """
import os, sys
sys.path.insert(0, "{root}")
from batchnpa.parallel.devices import configure_cpu_devices, batch_devices
n = configure_cpu_devices(2)
assert n == 2
import jax
assert len(jax.devices()) == 2, f"expected 2 devices, got {{len(jax.devices())}}"
devs = batch_devices("all")
assert len(devs) == 2
devs = batch_devices(1)
assert devs is None
devs = batch_devices(None)
assert devs is None
print("OK")
"""


def test_configure_cpu_devices_in_subprocess():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = DEVICE_SCRIPT.format(root=root)
    r = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OK" in r.stdout


# ---------------------------------------------------------------------------
# Certificate edge cases
# ---------------------------------------------------------------------------


def test_certify_instance_nonfinite_Y():
    from batchnpa.certify.bounds import certify_instance
    ms = build_moment_structure(CHSH_SCENARIO, "1")
    C, off = objective_matrices(ms, chsh())
    Y = np.full((ms.n, ms.n), np.nan)
    cert = certify_instance(ms, C[0], off[0], Y)
    assert cert.bound == np.inf


def test_certify_instance_gershgorin_fallback(monkeypatch):
    from batchnpa.certify.bounds import certify_instance
    from batchnpa.certify import bounds as cb
    ms = build_moment_structure(CHSH_SCENARIO, "1")
    C, off = objective_matrices(ms, chsh())
    Y = np.eye(ms.n)
    good = certify_instance(ms, C[0], off[0], Y)
    real = np.linalg.eigvalsh

    def flaky(A):
        if A.ndim == 3:
            raise np.linalg.LinAlgError("no converge")
        return real(A)

    monkeypatch.setattr(cb.np.linalg, "eigvalsh", flaky)
    cert = certify_instance(ms, C[0], off[0], Y)
    assert np.isfinite(cert.bound)
    assert cert.bound >= good.bound - 1e-12  # Gershgorin is valid, looser


def test_certify_instance_zero_C():
    from batchnpa.certify.bounds import certify_instance
    ms = build_moment_structure(CHSH_SCENARIO, "1")
    C = np.zeros((ms.n, ms.n))
    off = 0.0
    Y = np.eye(ms.n)
    cert = certify_instance(ms, C, off, Y)
    assert cert.bound >= 0  # zero expression, bound should be non-negative
