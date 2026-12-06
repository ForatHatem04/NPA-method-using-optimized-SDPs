import numpy as np
import pytest

from batchnpa.builder import (CGLMP3_SCENARIO, CHSH_SCENARIO, I3322_SCENARIO, Scenario,
                              build_moment_structure, chsh, full_to_cg, generating_words,
                              objective_matrices, random_batch)
from batchnpa.builder.reduce import canonical, reduce_word

A = lambda x, a=0: (0, x, a)
B = lambda y, b=0: (1, y, b)


def test_reduce_rules():
    assert reduce_word((A(0), A(0))) == (A(0),)                 # idempotent
    assert reduce_word((A(0, 0), A(0, 1))) is None              # orthogonal
    assert reduce_word((B(0), A(1))) == (A(1), B(0))            # commutation
    assert reduce_word((A(0), B(0), A(0))) == (A(0), B(0))      # commute, then merge
    assert reduce_word((A(0), A(1), A(0))) == (A(0), A(1), A(0))
    assert reduce_word(()) == ()
    assert canonical((A(1), A(0))) == canonical((A(0), A(1)))


@pytest.mark.parametrize("level,n", [("1", 5), ("1+AB", 9), ("2", 13)])
def test_chsh_sizes(level, n):
    assert len(generating_words(CHSH_SCENARIO, level)) == n


def test_chsh_level1_by_hand():
    ms = build_moment_structure(CHSH_SCENARIO, 1)
    # words: I, A0, A1, B0, B1
    assert ms.words == [(), (A(0),), (A(1),), (B(0),), (B(1),)]
    cls = ms.cls
    assert (cls == cls.T).all()
    # identity, 4 marginals, A0A1, B0B1, 4 correlators
    assert ms.G == 11 and ms.fixed_mask.sum() == 1
    for i in range(1, 5):
        assert cls[i, i] == cls[0, i]  # <P^2> = <P>
    assert len({cls[1, 3], cls[1, 4], cls[2, 3], cls[2, 4]}) == 4
    assert ms.fixed_vals[cls[0, 0]] == 1.0


def test_zero_group_appears_with_three_outcomes():
    ms = build_moment_structure(CGLMP3_SCENARIO, 1)
    # <A(0|0) A(1|0)> = 0
    i, j = ms.words.index((A(0, 0),)), ms.words.index((A(0, 1),))
    g = ms.cls[i, j]
    assert ms.fixed_mask[g] and ms.fixed_vals[g] == 0.0 and ms.group_words[g] is None


def test_full_to_cg_matches_probabilities():
    """Evaluate a random expression on a random no-signalling-consistent local box."""
    sc = Scenario(2, 3, 3, 2)
    rng = np.random.default_rng(1)
    c = rng.standard_normal((sc.outputs_a, sc.outputs_b, sc.inputs_a, sc.inputs_b))
    # local deterministic-mixture box -> marginals are consistent
    pa = rng.dirichlet(np.ones(sc.outputs_a), size=sc.inputs_a)    # (x, a)
    pb = rng.dirichlet(np.ones(sc.outputs_b), size=sc.inputs_b)    # (y, b)
    p = np.einsum("xa,yb->abxy", pa, pb)
    full_value = np.sum(c * p)
    g = full_to_cg(sc, c)
    from batchnpa.builder.objectives import _cg_index
    iA, iB, iAB = _cg_index(sc)
    v = g[0]
    for x in range(sc.inputs_a):
        for a in range(sc.outputs_a - 1):
            v += g[iA(x, a)] * pa[x, a]
    for y in range(sc.inputs_b):
        for b in range(sc.outputs_b - 1):
            v += g[iB(y, b)] * pb[y, b]
            for x in range(sc.inputs_a):
                for a in range(sc.outputs_a - 1):
                    v += g[iAB(x, y, a, b)] * pa[x, a] * pb[y, b]
    assert np.isclose(v, full_value)


def test_objective_inner_product_is_bell_value():
    ms = build_moment_structure(CHSH_SCENARIO, 1)
    C, off = objective_matrices(ms, chsh())
    # classical deterministic strategy: all outcomes 0 -> CHSH = 2
    # all CG moments of projectors on outcome 0 equal 1
    X = np.ones((ms.n, ms.n))
    assert np.isclose(np.sum(C[0] * X) + off[0], 2.0)


def test_random_batch_is_split_invariant():
    full = random_batch(I3322_SCENARIO, 10, seed_base=7)
    part = random_batch(I3322_SCENARIO, 4, seed_base=7, start=3)
    assert np.array_equal(full[3:7], part)
