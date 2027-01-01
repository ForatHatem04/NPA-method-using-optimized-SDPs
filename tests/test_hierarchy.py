"""Tests for the exact certificates of the CGLMP3 and I3322 relaxations."""

import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from batchnpa.builder import FAMILIES, LEVELS, build_moment_structure, local_bound
from batchnpa.hierarchy import (bell_weights, coefficients, main, solve_family, verify)

RECORDS = Path(__file__).resolve().parents[1] / "benchmarks" / "projector-hierarchy.json"

SIZES = {
    ("cglmp3", "1"): (9, 34),
    ("cglmp3", "1+AB"): (25, 98),
    ("cglmp3", "2"): (41, 250),
    ("i3322", "1"): (7, 22),
    ("i3322", "1+AB"): (16, 58),
    ("i3322", "2"): (28, 154),
}


def records():
    return json.loads(RECORDS.read_text())


def deterministic_moment(ms, alice, bob):
    """Moment vector of the deterministic strategy alice[x], bob[y] (exact 0 or 1)."""
    values = np.zeros(ms.G, dtype=object)
    for g, word in enumerate(ms.group_words):
        if word is None:
            continue
        if word == ():
            values[g] = 1
            continue
        ok = True
        for party, x, a in word:
            outcome = alice[x] if party == 0 else bob[x]
            ok = ok and outcome == a
        values[g] = int(ok)
    return values


def deterministic_strategies(sc):
    return [
        (tuple(0 for _ in range(sc.inputs_a)), tuple(0 for _ in range(sc.inputs_b))),
        (tuple(1 % sc.outputs_a for _ in range(sc.inputs_a)),
         tuple(1 % sc.outputs_b for _ in range(sc.inputs_b))),
        (tuple(x % sc.outputs_a for x in range(sc.inputs_a)),
         tuple(y % sc.outputs_b for y in range(sc.inputs_b))),
    ]


@pytest.mark.parametrize("name, level", list(SIZES))
def test_known_dimensions(name, level):
    ms = build_moment_structure(FAMILIES[name][0], level)
    assert (ms.n, ms.G) == SIZES[(name, level)]
    assert len(set(ms.words)) == ms.n
    assert int(ms.fixed_mask.sum()) >= 1
    assert int(ms.counts.sum()) == ms.n**2


@pytest.mark.parametrize("name", ["cglmp3", "i3322"])
def test_levels_are_leading_principal_submatrices(name):
    sc = FAMILIES[name][0]
    levels = [build_moment_structure(sc, level) for level in LEVELS]
    for small, big in zip(levels[:-1], levels[1:], strict=True):
        assert big.words[: small.n] == small.words
        for i in range(small.n):
            for j in range(small.n):
                assert small.group_words[small.cls[i, j]] == big.group_words[big.cls[i, j]]


@pytest.mark.parametrize("name, level", list(SIZES))
def test_joint_probabilities_on_deterministic_strategies(name, level):
    sc = FAMILIES[name][0]
    ms = build_moment_structure(sc, level)
    _, joint = coefficients(ms)
    for alice, bob in deterministic_strategies(sc):
        m = deterministic_moment(ms, alice, bob)
        values = joint @ m
        sums = np.zeros((sc.inputs_a, sc.inputs_b))
        for row, value in enumerate(values):
            a, rest = divmod(row, sc.outputs_b * sc.inputs_a * sc.inputs_b)
            b, rest = divmod(rest, sc.inputs_a * sc.inputs_b)
            x, y = divmod(rest, sc.inputs_b)
            assert int(value) == int(alice[x] == a and bob[y] == b)
            sums[x, y] += int(value)
        np.testing.assert_array_equal(sums, 1)


@pytest.mark.parametrize("name", ["cglmp3", "i3322"])
def test_local_bound_from_deterministic_strategies(name):
    sc, bell = FAMILIES[name]
    cg = bell()
    ms = build_moment_structure(sc, "1")
    weights = bell_weights(ms, cg)
    values = []
    for alice in product(range(sc.outputs_a), repeat=sc.inputs_a):
        for bob in product(range(sc.outputs_b), repeat=sc.inputs_b):
            m = deterministic_moment(ms, alice, bob)
            values.append(sum(int(w) * int(v) for w, v in zip(weights, m)))
    assert max(values) == int(round(float(local_bound(sc, cg)[0])))


@pytest.mark.parametrize("record", records()["runs"],
                         ids=lambda r: f"{r['family']}-{r['level']}")
def test_recorded_certificates_verify(record):
    sc, bell = FAMILIES[record["family"]]
    ms = build_moment_structure(sc, record["level"])
    assert (ms.n, ms.G) == (record["matrix_size"], record["groups"])
    weights = bell_weights(ms, bell())
    _, joint = coefficients(ms)
    numerator, denominator = verify(ms, weights, joint, record["proof"])
    assert (numerator, denominator) == (record["upper_numerator"],
                                       record["upper_denominator"])
    bound = numerator / denominator
    assert bound >= record["scs_estimate"]
    assert bound - record["scs_estimate"] < 1e-5
    assert bound >= record["local_bound"]


def test_any_certificate_is_a_valid_bound():
    record = records()["runs"][-1]
    sc, bell = FAMILIES[record["family"]]
    ms = build_moment_structure(sc, record["level"])
    weights = bell_weights(ms, bell())
    _, joint = coefficients(ms)
    tight, tight_denominator = verify(ms, weights, joint, record["proof"])
    zero = {"scale": 1 << 16, "psd_factor": [[0] * ms.n for _ in range(ms.n)],
            "probability_multipliers": [0] * len(joint)}
    loose, denominator = verify(ms, weights, joint, zero)
    free = int(sum(abs(int(w)) for w in weights[~ms.fixed_mask]))
    assert loose / denominator >= tight / tight_denominator
    assert loose / denominator == free + int(weights[ms.group_of(())])


def test_verify_rejects_malformed_certificates():
    record = records()["runs"][0]
    sc, bell = FAMILIES[record["family"]]
    ms = build_moment_structure(sc, record["level"])
    weights = bell_weights(ms, bell())
    _, joint = coefficients(ms)
    good = record["proof"]
    assert verify(ms, weights, joint, good) == (record["upper_numerator"],
                                               record["upper_denominator"])

    def mutated(**changes):
        proof = json.loads(json.dumps(good))
        proof.update(changes)
        return proof

    with pytest.raises(ValueError, match="scale"):
        verify(ms, weights, joint, mutated(scale=0))
    with pytest.raises(ValueError, match="scale"):
        verify(ms, weights, joint, mutated(scale=1.5))
    with pytest.raises(ValueError, match="psd_factor"):
        verify(ms, weights, joint, mutated(psd_factor=[[0]]))
    with pytest.raises(ValueError, match="probability multipliers"):
        verify(ms, weights, joint, mutated(probability_multipliers=[0]))
    negative = list(good["probability_multipliers"])
    negative[0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        verify(ms, weights, joint, mutated(probability_multipliers=negative))
    factor = [row[:] for row in good["psd_factor"]]
    factor[0][0] = 0.5
    with pytest.raises(ValueError, match="integers"):
        verify(ms, weights, joint, mutated(psd_factor=factor))
    with pytest.raises(ValueError, match="group weights"):
        verify(ms, weights[:-1], joint, good)


def bound(record):
    return record["upper_numerator"] / record["upper_denominator"]


def test_known_values_are_reproduced():
    cglmp3 = solve_family("cglmp3", "1")
    assert cglmp3["local_bound"] == 2
    assert abs(bound(cglmp3) - (2 + 2 / math.sqrt(3))) < 1e-6
    assert bound(cglmp3) >= cglmp3["scs_estimate"]

    i3322 = solve_family("i3322", "1")
    assert i3322["local_bound"] == 0
    assert abs(bound(i3322) - (math.sqrt(3) - 1) / 2) < 1e-6
    assert bound(i3322) >= i3322["scs_estimate"]

    cglmp3_ab = solve_family("cglmp3", "1+AB")
    cglmp3_2 = solve_family("cglmp3", "2")
    for record in (cglmp3_ab, cglmp3_2):
        # exact arithmetic: never below the true value; how far above depends on the accuracy
        # SCS reaches on the platform (9e-7 on macOS, 1.2e-6 on Linux)
        assert 0 <= bound(record) - (1 + math.sqrt(11 / 3)) < 5e-6
    assert bound(cglmp3_2) <= bound(cglmp3_ab) + 5e-6      # equal values, solver accuracy

    i3322_ab = solve_family("i3322", "1+AB")
    i3322_2 = solve_family("i3322", "2")
    for record in (i3322_ab, i3322_2):
        assert 0.25093 < bound(record) < 0.2515
    assert bound(i3322_2) <= bound(i3322_ab) + 5e-6


def test_cli_writes_records(tmp_path, capsys):
    path = tmp_path / "records.json"
    main(["--family", "i3322", "--level", "1", "--out", str(path)])
    record = json.loads(path.read_text())
    assert [run["level"] for run in record["runs"]] == ["1"]
    run = record["runs"][0]
    assert run["upper_denominator"] == run["proof"]["scale"] ** 2
    assert json.loads(capsys.readouterr().out)["runs"][0]["family"] == "i3322"
    with pytest.raises(SystemExit):
        main(["--tolerance", "0"])


def test_scs_recheck_confirms_certified_bounds():
    from batchnpa.check_hierarchy import check

    result = check(RECORDS, tolerance=1e-12, comparison_tolerance=1e-7)
    assert result["passed"]
    assert len(result["runs"]) == len(SIZES)
    with pytest.raises(ValueError):
        check(RECORDS, tolerance=0.0, comparison_tolerance=1e-7)
