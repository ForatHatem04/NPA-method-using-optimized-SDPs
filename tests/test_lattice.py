"""Symmetry reduction and certified values of the I3322 moment-selection lattice."""
from math import comb
from pathlib import Path

import numpy as np
import pytest

from batchnpa.builder import (I3322_SCENARIO, build_moment_structure, i3322, level_mask,
                              masks_from_bits)
from batchnpa.lattice.analyze import best_per_k, full_table, subset_min, superset_max, thresholds
from batchnpa.lattice.small_sdp import IPMSubsets, SubsetSolver
from batchnpa.lattice.symmetry import (apply_action, canonical, orbit_table, popcount, row_action,
                                       stabilizer)

TABLE = Path(__file__).resolve().parents[1] / "results/pasc27/lattice/lattice.npz"


@pytest.fixture(scope="module")
def setup():
    ms = build_moment_structure(I3322_SCENARIO, "2")
    H = stabilizer(ms, i3322())
    perms = row_action(ms, H)
    return ms, H, perms, orbit_table(perms, 21)


def test_orbits(setup):
    ms, H, perms, T = setup                              # Burnside is checked in orbit_table
    assert len(H) == 8 and len(T["reps"]) == 271632
    size = np.bincount(T["canonical"])[T["reps"]]
    k = popcount(T["reps"])
    assert [int(size[k == j].sum()) for j in range(22)] == [comb(21, j) for j in range(22)]
    b = np.random.default_rng(0).integers(0, 1 << 21, 50).astype(np.uint32)
    assert np.array_equal(canonical(perms, b), T["canonical"][b])


def test_value_is_constant_on_orbits_and_monotone(setup):
    """Both solvers: intervals of one orbit overlap, and adding a row cannot raise the value.
    Validity is strict; tightness is only asked of our own solver (Clarabel's last digits
    depend on the platform)."""
    ms, _, perms, _ = setup
    b = np.array([0b000001000011000110011], dtype=np.uint32)
    images = np.unique([apply_action(p, b)[0] for p in perms])
    assert len(images) > 1
    lo, up = [], []
    for S in (SubsetSolver(ms, i3322()), IPMSubsets(ms, i3322(), 1e-9)):
        r = S.solve(masks_from_bits(ms, images))
        lo, up = np.append(lo, r["lower"]), np.append(up, r["upper"])
        more = S.solve(masks_from_bits(ms, images[:1] | np.uint32(1 << 20)))
        assert more["lower"][0] <= r["upper"].min()
    assert lo.max() <= up.min() and (r["upper"] - r["lower"]).max() < 1e-6


def test_named_levels(setup):
    ms = setup[0]
    r = IPMSubsets(ms, i3322()).solve(np.stack([level_mask(ms, x) for x in ("1", "1+AB", "2")]))
    for v, lo, up in zip((0.375, 0.2514709, 0.2509397), r["lower"], r["upper"]):
        assert lo - 1e-7 <= v <= up + 1e-7


def test_transforms_against_brute_force():
    N = 6
    a = np.random.default_rng(1).standard_normal(1 << N)
    s = np.arange(1 << N)
    lo, up = superset_max(a, N), subset_min(a, N)
    for S in s:
        assert up[S] == a[(s & S) == s].min() and lo[S] == a[(s & S) == S].max()


@pytest.mark.skipif(not TABLE.exists(), reason="certified lattice table not present")
def test_stored_table(setup):
    """The recorded lattice: consistent, and a random sample re-solves to the same values."""
    ms, _, _, T = setup
    with np.load(TABLE) as z:
        d = {k: z[k] for k in z.files}
    lo, up = full_table(d, T["canonical"], 21)
    rows = best_per_k(lo, up, T["canonical"], 21)
    # k = 8 reaches the 1+AB value, not the level-2 value, which needs k = 16
    assert abs(rows[8]["upper"] - 0.2514709) < 1e-6 and rows[8]["lower"] > up[-1] + 5e-4
    assert rows[15]["lower"] > up[-1] + 2e-5 and rows[16]["upper"] < lo[-1] + 1e-6
    t = thresholds(rows, (lo[0], up[0]), (lo[-1], up[-1]))
    assert t["0.05"] == {"k_star": 8, "proven_too_small": 7} == t["0.01"]
    pick = np.random.default_rng(2).choice(len(d["bits"]), 40, replace=False)
    r = SubsetSolver(ms, i3322()).solve(masks_from_bits(ms, d["bits"][pick]))
    assert (r["lower"] <= d["upper"][pick]).all() and (d["lower"][pick] <= r["upper"]).all()


def test_saturation_in_exact_arithmetic(setup):
    """Which optimal k-subset reaches the level-2 value, proven with fractions only: not
    k = 8 (reported in arXiv:2607.14755) and not k = 15; k = 16 does, to 1e-7."""
    from fractions import Fraction
    from batchnpa.lattice.exact import lower_bound, positive_definite, upper_bound
    assert positive_definite([[Fraction(2), Fraction(1)], [Fraction(1), Fraction(1)]])
    assert not positive_definite([[Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]])
    ms = setup[0]
    cg = i3322()
    # the certified best subsets of size 8, 15, 16 (results/pasc27/lattice), and level 2
    M = masks_from_bits(ms, [0b11111111, 0b10101110101011111111, 0b110101110101011111111, (1 << 21) - 1])
    assert M.sum(1).tolist() == [15, 22, 23, 28]
    s = IPMSubsets(ms, cg, 1e-9)
    r = s.solve(M)
    y = (1 - 1e-8) * r["y"] + 1e-8 * s.ipm.g0            # a little of Gamma0: strictly inside
    lo = [lower_bound(ms, cg, y[k], np.flatnonzero(M[k])) for k in range(4)]
    up = [upper_bound(ms, cg, r["Y"][k]) for k in range(4)]
    assert all(a <= b for a, b in zip(lo, up))
    assert lo[0] - up[3] > Fraction(5, 10 ** 4)
    assert lo[1] - up[3] > Fraction(2, 10 ** 5)
    assert up[2] - lo[3] < Fraction(1, 10 ** 6)


def test_flora_et_al_use_the_same_inequality(setup):
    """I3322 as printed in arXiv:2607.14755, eq. (I3322), read as projector moments, is ours
    after swapping inputs 0 and 1 of both parties; so subsets correspond word by word."""
    from batchnpa.builder.objectives import cg_words
    A, B = (lambda x: (0, x, 0)), (lambda y: (1, y, 0))
    theirs = {(A(0), B(0)): 1, (A(0), B(1)): 1, (A(1), B(0)): 1, (A(1), B(1)): 1, (A(0), B(2)): -1,
              (A(1), B(2)): 1, (A(2), B(0)): -1, (A(2), B(1)): 1, (A(1),): -1, (B(0),): -1, (B(1),): -2}
    swap = {0: 1, 1: 0, 2: 2}
    ours = {w: c for w, c in zip(cg_words(I3322_SCENARIO), i3322()) if c}
    assert {tuple((p, swap[x], a) for p, x, a in w): c for w, c in theirs.items()} == ours
    ms, _, _, _ = setup
    cand = [ms.words[r] for r in np.flatnonzero(~level_mask(ms, "1"))]
    assert {tuple((p, swap[x], a) for p, x, a in w) for w in cand} == set(cand) and len(cand) == 21


def test_popcount_needs_no_numpy_2(monkeypatch):
    monkeypatch.delattr(np, "bitwise_count", raising=False)          # pyproject allows NumPy 1.24
    b = np.concatenate([np.arange(5000), [2 ** 21 - 1, 2 ** 32 - 1]]).astype(np.uint32)
    assert popcount(b).tolist() == [int(x).bit_count() for x in b] and popcount(b).dtype == np.int64
    assert popcount(b[::-3].reshape(-1, 2)).shape == (len(b[::-3]) // 2, 2) and popcount(np.uint32(7)) == 3
