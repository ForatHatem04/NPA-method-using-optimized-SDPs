import numpy as np
import pytest

from batchnpa.bench import lattice as L
from batchnpa.builder import I3322_SCENARIO, build_moment_structure


@pytest.fixture(scope="module")
def perms():
    ms = build_moment_structure(I3322_SCENARIO, "2")
    return L.word_permutations(ms, L.stabilizer())


def test_stabilizer_is_a_group_of_order_8(perms):
    assert len(L.stabilizer()) == 8 and len(perms) == 8
    S = {tuple(p) for p in perms}
    assert all(tuple(np.asarray(a)[np.asarray(b)]) in S for a in perms for b in perms)


def test_orbits_cover_the_lattice(perms):
    reps, sizes = L.orbit_representatives(perms)
    assert sizes.sum() == 1 << 21 and len(reps) == 271632
    assert set(np.unique(sizes)) <= {1, 2, 4, 8}


def test_symmetric_subsets_have_equal_certified_values(perms):
    pytest.importorskip("clarabel")
    L._init("CLARABEL", 1e-9)
    m = 0b101100100010011001
    imgs = [sum(1 << int(p[i]) for i in range(21) if (m >> i) & 1) for p in perms]
    r = L._solve_masks(imgs)
    v = np.array([x[1] for x in r]); b = np.array([x[2] for x in r])
    assert np.ptp(v) < 1e-6
    assert np.all(b >= v - 1e-7) and np.all(np.isfinite(b))
