from fractions import Fraction

import jax
import numpy as np
import pytest

from batchnpa.pilot.bench import run
from batchnpa.pilot.certificate import certify, dual_feasible
from batchnpa.pilot.reference import reference_value
from batchnpa.pilot.solver import CHSH, make_batch, project_affine, project_psd, solve


def test_projections():
    raw = make_batch(6)
    affine = np.asarray(project_affine(raw))
    np.testing.assert_array_equal(affine, affine.swapaxes(-1, -2))
    np.testing.assert_array_equal(np.diagonal(affine, axis1=-2, axis2=-1), 1)
    np.testing.assert_array_equal(project_affine(affine), affine)
    indefinite = np.array([[[1.0, 2.0], [2.0, 1.0]]], dtype=np.float32)
    psd = np.asarray(project_psd(indefinite))
    np.testing.assert_allclose(psd, 1.5, atol=1e-6)
    assert np.linalg.eigvalsh(psd).min() >= -1e-6
    np.testing.assert_allclose(project_psd(psd), psd, atol=1e-6)


def test_known_value_and_freezing():
    weights = np.stack([CHSH, 0 * CHSH, -2 * CHSH])
    out = jax.device_get(solve(weights))
    assert out.converged.all()
    assert out.iterations[1] == 1
    np.testing.assert_allclose(out.estimate, [8**0.5, 0, 2 * 8**0.5], atol=5e-5)
    for i, square in enumerate((8, 0, 32)):
        cert = certify(weights[i], out.dual_diagonal[i], out.moment[i, 0, 1])
        assert 0 <= cert.lower**2 <= square <= cert.upper**2
        assert cert.upper - cert.lower < 1e-4
    single = jax.device_get(solve(weights[:1]))
    np.testing.assert_allclose(single.moment[0], out.moment[0], atol=5e-6)


@pytest.mark.parametrize("steps", [1, 2000])
def test_independent_projector_sdp(steps):
    weights = make_batch(8, seed=42)
    out = jax.device_get(solve(weights, max_iterations=steps))
    if steps == 1:
        assert not out.converged[0]
    for i, w in enumerate(weights):
        cert = certify(w, out.dual_diagonal[i], out.moment[i, 0, 1])
        reference = reference_value(w)
        assert float(cert.lower) - 2e-6 <= reference <= float(cert.upper) + 2e-6
        if steps == 2000:
            assert cert.upper - cert.lower < 1e-4
        half = [[Fraction(float(v)) / 2 for v in row] for row in w]
        assert dual_feasible(half, cert.dual_diagonal)


def test_singular_and_nonfinite_hints():
    for w, value in ((np.zeros((2, 2)), 0), (np.diag([0, 3]), 3)):
        cert = certify(w, np.full(4, np.nan), np.nan)
        assert cert.lower == cert.upper == value
    assert not dual_feasible([[1, 0], [0, 0]], [0, 0, 1, 1])
    assert not dual_feasible([[1, 1], [0, 0]], [1, 1, 1, 1])
    with pytest.raises(ValueError):
        certify(np.full((2, 2), np.nan), np.zeros(4), 0.5)


def test_seeded_prefix_and_missed_accuracy(tmp_path):
    np.testing.assert_array_equal(make_batch(8, 42)[:4], make_batch(4, 42))
    path = tmp_path / "certs.jsonl"
    report = run(
        size=4, repeats=1, max_iterations=1, target_gap=1e-9, records_path=path
    )
    assert report["repeats"][0]["within_target"] < 4
    assert len(path.read_text().splitlines()) == 4
    if jax.devices()[0].platform != "gpu":
        with pytest.raises(RuntimeError, match="GPU"):
            run(require_gpu=True)
