"""Splitting a batch over several devices must give the same results as one device.

Runs in a subprocess: the CPU device count is fixed when JAX initialises.
"""
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("jax")

SCRIPT = textwrap.dedent("""
    from batchnpa.parallel.devices import configure_cpu_devices, batch_devices
    configure_cpu_devices(4)
    import numpy as np, jax, jax.numpy as jnp
    from batchnpa.builder import CHSH_SCENARIO, build_moment_structure, objective_matrices, random_batch
    from batchnpa.solvers import ADMMSettings
    from batchnpa.solvers.admm_jax import BatchedADMM
    assert len(jax.devices()) == 4
    ms = build_moment_structure(CHSH_SCENARIO, "1+AB")
    C, off = objective_matrices(ms, random_batch(CHSH_SCENARIO, 10, seed_base=3))  # 10: not a multiple of 4
    for proj, slots in (("eigh", None), ("poly-single", None), ("eigh", 4)):
        st = ADMMSettings(tol=1e-5, psd_projection=proj, slots=slots)
        one = BatchedADMM(ms, st, dtype=jnp.float32).solve(C, off)
        many = BatchedADMM(ms, st, dtype=jnp.float32, devices=batch_devices("all")).solve(C, off)
        assert many.meta["n_devices"] == 4 and len(many.iters) == 10
        if slots:
            assert many.meta["refills"] > 0
        assert np.array_equal(one.iters, many.iters), (one.iters, many.iters)
        assert np.allclose(one.primal_value, many.primal_value, atol=1e-5)
    print("OK")
""")


def test_sharded_batch_matches_single_device():
    r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]
