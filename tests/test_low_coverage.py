"""Tests for low-coverage modules: reference solvers, run log, energy, bench compare."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from batchnpa.builder import CHSH_SCENARIO, build_moment_structure, chsh, objective_matrices


# ---------------------------------------------------------------------------
# reference.py — solver_kwargs / solve_one edge cases
# ---------------------------------------------------------------------------


def test_solver_kwargs_known_solvers():
    from batchnpa.solvers.reference import solver_kwargs
    assert solver_kwargs("SCS", threads=2, tol=1e-7) == {"eps_abs": 1e-7, "eps_rel": 1e-7}
    assert solver_kwargs("SCS") == {"eps_abs": 1e-8, "eps_rel": 1e-8}
    kw = solver_kwargs("MOSEK", threads=4, tol=1e-9)
    p = kw["mosek_params"]
    assert p["MSK_IPAR_NUM_THREADS"] == 4
    assert p["MSK_DPAR_INTPNT_CO_TOL_REL_GAP"] == 1e-9
    assert solver_kwargs("CLARABEL", threads=1, tol=None) == {"max_threads": 1}
    assert solver_kwargs("unknown", tol=1e-6) == {"eps": 1e-6}
    assert solver_kwargs("unknown", tol=None) == {}


def test_reference_solve_one_chsh_level1():
    """SCS on CHSH level 1 should give 2√2 (CVXPY must be installed)."""
    pytest.importorskip("cvxpy")
    from batchnpa.solvers.reference import solve_one
    ms = build_moment_structure(CHSH_SCENARIO, "1")
    C, off = objective_matrices(ms, chsh())
    value, seconds = solve_one(ms, C[0], float(off[0]), "SCS", eps_abs=1e-8, eps_rel=1e-8)
    assert seconds >= 0
    assert abs(value - 2 * np.sqrt(2)) < 2e-3


def test_reference_solve_batch_small():
    pytest.importorskip("cvxpy")
    from batchnpa.solvers.reference import solve_batch
    ms = build_moment_structure(CHSH_SCENARIO, "1")
    C, off = objective_matrices(ms, chsh())
    # batch of 2 identical instances
    C2 = np.stack([C[0], C[0]])
    off2 = np.stack([off[0], off[0]])
    vals, times = solve_batch(ms, C2, off2, "SCS", eps_abs=1e-8, eps_rel=1e-8)
    assert vals.shape == (2,)
    assert np.allclose(vals, vals[0])
    assert times.shape == (2,)


# ---------------------------------------------------------------------------
# runlog.py — _jsonable, environment, append_run to temp file
# ---------------------------------------------------------------------------


def test_jsonable_dataclass_and_arrays():
    from batchnpa.bench.runlog import _jsonable
    import dataclasses

    @dataclasses.dataclass
    class Point:
        x: float
        y: int

    d = _jsonable(Point(1.5, 2))
    assert d == {"x": 1.5, "y": 2}
    arr = _jsonable(np.array([1, 2, 3]))
    assert arr == [1, 2, 3]
    assert _jsonable(3.14) == "3.14"
    assert _jsonable("hi") == "hi"


def test_environment_has_required_keys():
    from batchnpa.bench.runlog import environment
    env = environment()
    for key in ("os", "cpu_model", "cpu_logical", "cpu_usable", "versions", "threads", "gpu"):
        assert key in env, env.keys()
    assert isinstance(env["versions"], dict)
    assert "python" in env["versions"]


def test_append_run_writes_valid_jsonl():
    from batchnpa.bench.runlog import append_run
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "runs.jsonl"
        rid = append_run(
            "compare",
            {"tol": 1e-5, "max_iter": 100},
            {"violations": 0, "cases": [{"case": "chsh:1", "bound": 2.828}]},
            label="local-bench",
            path=path,
        )
        assert isinstance(rid, str) and len(rid) == 12
        line = path.read_text().strip()
        rec = json.loads(line)
        assert rec["run_id"] == rid
        assert rec["kind"] == "compare"
        assert rec["label"] == "local-bench"
        assert rec["results"]["violations"] == 0
        assert "git" in rec and "env" in rec


# ---------------------------------------------------------------------------
# energy.py — GPUEnergy context manager on a machine without GPU
# ---------------------------------------------------------------------------


def test_gpu_energy_no_gpu_returns_none():
    from batchnpa.bench.energy import GPUEnergy, gpu_info
    info = gpu_info()
    # No NVIDIA GPU on this machine: should return None gracefully
    assert info is None
    with GPUEnergy() as e:
        pass
    assert e.joules is None
    assert e.method is None


def test_cpu_energy_no_rapl():
    from batchnpa.bench.energy import CPUEnergy
    e = CPUEnergy()
    # macOS has no /sys/class/powercap
    assert e.method in ("rapl-unavailable", "rapl-no-permission")
    assert e.joules is None


# ---------------------------------------------------------------------------
# bench/compare.py — ref_kwargs and compare_case (SCS backend, tiny batch)
# ---------------------------------------------------------------------------


def test_compare_case_scS():
    from batchnpa.bench.compare import compare_case
    pytest.importorskip("cvxpy")
    row = compare_case(
        "chsh", CHSH_SCENARIO, "1", batch=4, seed=0,
        solver="SCS", threads=1, ref_tol=1e-6,
        settings=None, backend="numpy", dtype="float64",
    )
    assert row["case"] == "chsh"
    assert row["level"] == "1"
    assert row["batch"] == 4
    assert row["violations"] >= 0
    assert row["admm_converged"] >= 0.0
    assert row["ref_solver"] == "SCS"


# ---------------------------------------------------------------------------
# pilot/check_reference.py — validation helper on tiny fixture
# ---------------------------------------------------------------------------


def test_check_reference_on_tiny_fixture():
    pytest.importorskip("cvxpy")
    from batchnpa.pilot.check_reference import check
    from fractions import Fraction
    # Valid certificate: diagonal C, feasible dual diagonal
    row = {
        "index": 0,
        "weights": [[1.0, 0.0], [0.0, 1.0]],
        "lower": 2.0,
        "upper": 8.0,
        "dual_diagonal": [2, 2, 2, 2],
        "alice_overlap": 0.0,
        "estimate": 2.5,
    }
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "rec.jsonl"
        path.write_text(json.dumps(row) + "\n")
        result = check(path, solver="SCS", tolerance=1e-3)
        assert result["instances"] == 1
        assert isinstance(result["passed"], bool)


# ---------------------------------------------------------------------------
# operators.py — normalize_level, generating_words, Scenario
# ---------------------------------------------------------------------------


def test_normalize_level_valid_and_invalid():
    from batchnpa.builder.operators import normalize_level
    assert normalize_level("1") == "1"
    assert normalize_level("1+AB") == "1+AB"
    assert normalize_level("2") == "2"
    assert normalize_level("1+AB+AAB+ABB") == "1+AB+AAB+ABB"
    assert normalize_level("  1  +  ab  ") == "1+AB"
    for bad in ("", "1+AB+", "1+XY", "abc", "1+A2"):
        with pytest.raises(ValueError, match="unsupported NPA level"):
            normalize_level(bad)


def test_generating_words_count_and_identity():
    from batchnpa.builder import CHSH_SCENARIO, I3322_SCENARIO
    from batchnpa.builder.operators import generating_words
    w1 = generating_words(CHSH_SCENARIO, "1")
    assert w1[0] == ()  # identity first
    # Level 1: identity + single-operator words = 1 + ka + kb = 5 for CHSH
    assert len(w1) == 1 + 2 + 2
    # higher levels include lower-level words as leading submatrix
    w2 = generating_words(CHSH_SCENARIO, "2")
    assert len(w2) >= len(w1)
    assert w2[: len(w1)] == w1
    # 1+AB has more words than 1
    w1ab = generating_words(CHSH_SCENARIO, "1+AB")
    assert len(w1ab) > len(w1)


def test_scenario_ops_and_n_cg():
    from batchnpa.builder import CHSH_SCENARIO, I3322_SCENARIO, CGLMP3_SCENARIO
    # CHSH: 2 inputs x 1 output each party = 2 ops per party
    assert len(CHSH_SCENARIO.ops(0)) == 2
    assert len(CHSH_SCENARIO.ops(1)) == 2
    assert CHSH_SCENARIO.n_cg == 1 + 2 + 2 + 2 * 2  # 9
    # I3322: 3 inputs x 1 output = 3 ops per party
    assert len(I3322_SCENARIO.ops(0)) == 3
    assert len(I3322_SCENARIO.ops(1)) == 3
    assert I3322_SCENARIO.n_cg == 1 + 3 + 3 + 3 * 3  # 16
    # CGLMP3: 2 inputs x 2 outputs = 4 ops per party
    assert len(CGLMP3_SCENARIO.ops(0)) == 4
    assert CGLMP3_SCENARIO.n_cg == 1 + 4 + 4 + 4 * 4  # 25


# ---------------------------------------------------------------------------
# polyproj.py — gemm_count, proj_psd_poly_numpy
# ---------------------------------------------------------------------------


def test_gemm_count():
    from batchnpa.solvers.polyproj import gemm_count, SINGLE, HALF
    single = gemm_count("poly-single")
    half = gemm_count("poly-half")
    assert single == 3 * len(SINGLE) + 1  # 3 GEMMs per coefficient + final X@Y
    assert half == 3 * len(HALF) + 1


def test_proj_psd_poly_numpy_psd_and_idempotent():
    from batchnpa.solvers.polyproj import proj_psd_poly_numpy
    rng = np.random.default_rng(0)
    V = rng.standard_normal((4, 5, 5))
    V = 0.5 * (V + np.swapaxes(V, -1, -2))  # symmetric
    P = proj_psd_poly_numpy(V)
    assert P.shape == V.shape
    # Result is PSD
    for b in range(P.shape[0]):
        eig = np.linalg.eigvalsh(P[b])
        assert eig.min() > -1e-4
    # Idempotent-ish: projecting again changes little
    P2 = proj_psd_poly_numpy(P)
    assert np.allclose(P, P2, atol=1e-3)


def test_proj_psd_poly_numpy_zero_and_identity():
    from batchnpa.solvers.polyproj import proj_psd_poly_numpy
    Z = np.zeros((3, 4, 4))
    assert np.allclose(proj_psd_poly_numpy(Z), 0.0)
    I = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
    P = proj_psd_poly_numpy(I)
    assert np.allclose(P, I, atol=1e-4)

