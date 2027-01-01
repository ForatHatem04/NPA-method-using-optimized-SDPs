import numpy as np
import pytest

from batchnpa.builder import (CHSH_SCENARIO, I3322_SCENARIO, build_moment_structure,
                              correlator_marginal_batch, local_bound, objective_matrices)
from batchnpa.screen import geometry as g
from batchnpa.screen.library import Library, corr_to_cg, repair_points, screen
from batchnpa.screen.rigor import lam_max_upper, lam_min_lower


@pytest.mark.parametrize("sc", [CHSH_SCENARIO, I3322_SCENARIO])
def test_group_is_signed_permutations_of_the_local_polytope(sc):
    P = g.relabelling_group(sc)
    assert len(P) == g.group_order(sc)
    D = g.deterministic_corr(sc)
    keys = {r.tobytes() for r in D}
    assert all((D @ Pg.T)[k].tobytes() in keys for Pg in P[:64] for k in range(len(D)))


@pytest.mark.parametrize("sc,level", [(CHSH_SCENARIO, "1"), (CHSH_SCENARIO, "2"),
                                      (I3322_SCENARIO, "1"), (I3322_SCENARIO, "1+AB"),
                                      (I3322_SCENARIO, "2")])
def test_interior_point_is_strictly_feasible(sc, level):
    ms = build_moment_structure(sc, level)
    G0, mu = g.interior_point(ms)
    assert mu > 1e-3 and g.affine_feasible(ms, G0[None])[0]


def test_rigorous_eigenvalue_bounds():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((10, 20, 20))
    A = A + A.transpose(0, 2, 1)
    lam = np.linalg.eigvalsh(A)
    assert (lam_min_lower(A) <= lam[:, 0]).all() and (lam_max_upper(A) >= lam[:, -1]).all()
    assert (lam[:, 0] - lam_min_lower(A)).max() < 1e-6


def test_corr_roundtrip():
    rng = np.random.default_rng(1)
    d = rng.standard_normal((5, g.dim(I3322_SCENARIO)))
    d0, d2, err = g.cg_to_corr(I3322_SCENARIO, corr_to_cg(I3322_SCENARIO, np.ones(5), d))
    assert np.abs(d2 - d).max() < 1e-13 and np.abs(d0 - 1).max() < 1e-13


def test_screening_is_sound_on_chsh():
    """Library from 24 solved CHSH instances; every screened label agrees with the truth."""
    from batchnpa.certify.bounds import _certify_chunk
    from batchnpa.solvers.reference import _pool_solve, process_pool
    sc = CHSH_SCENARIO
    ms = build_moment_structure(sc, "1+AB")
    cg = correlator_marginal_batch(sc, 40, 0.5, seed_base=3)
    C, off = objective_matrices(ms, cg)
    pool, _, _ = process_pool(ms, 1, "CLARABEL", 1e-9)
    rows = pool.submit(_pool_solve, [(i, C[i], float(off[i])) for i in range(40)]).result()
    pool.shutdown()
    v = np.array([r[1] for r in rows])
    X = np.stack([r[5] for r in rows])
    ub = _certify_chunk(ms, C, off, np.stack([r[6] for r in rows]))["bound"]

    lib = Library.empty(sc, orbits=True)
    lib.add_cuts(cg[:24], ub[:24])
    G0, mu = g.interior_point(ms)
    y, e, _ = repair_points(ms, X, G0, mu)
    lib.add_points(y[:24], e[:24])
    L, Lmin = local_bound(sc, cg[24:]), -local_bound(sc, -cg[24:])
    r = screen(lib, cg[24:], L, Lmin, 1e-4, Ks=(64,))
    assert (r["upper"] >= v[24:] - 1e-7).all() and (r["lower"] <= ub[24:]).all()
    assert (r["upper"] >= r["lower"]).all()
    assert (r["label"] != 0).any()


@pytest.mark.parametrize("K", [5, 64, 400])
def test_dual_simplex_matches_highs(K):
    """The dense dual simplex reaches the HiGHS optimum of the transfer LP, also with
    duplicated (degenerate) rows, and its early stop still certifies the target."""
    from batchnpa.screen.library import _dual_simplex_alpha, _lp_alpha, _rigorous_U
    rng = np.random.default_rng(K)
    m = 15
    for trial in range(20):
        c = rng.standard_normal(m)
        Ck = rng.standard_normal((K, m))
        Ck = np.concatenate([Ck, Ck[: K // 4]])                     # duplicate rows
        bk = np.abs(Ck).sum(1) * rng.uniform(0.2, 1.0, len(Ck))     # y = 0 is feasible
        bk[K:] = bk[: K // 4]
        U_ref = _rigorous_U(c, Ck, bk, _lp_alpha(c, Ck, bk, "highs-ds"))
        a = _dual_simplex_alpha(c, Ck, bk)
        assert (a >= 0).all()
        U = _rigorous_U(c, Ck, bk, a)
        assert U <= U_ref + 1e-8 * (1 + abs(U_ref))
        target = U_ref + 0.1 * (np.abs(c).sum() - U_ref)
        assert _rigorous_U(c, Ck, bk, _dual_simplex_alpha(c, Ck, bk, target)) <= target + 1e-9


def test_orbit_index_finds_every_close_image():
    """Every orbit image within tau / 2 of a canonical query is stored, and the
    two-stage top-K equals a brute-force top-K over the stored images."""
    from batchnpa.screen.library import _OrbitIndex
    sc = I3322_SCENARIO
    lib = Library.empty(sc, orbits=True, tau=None)
    rng = np.random.default_rng(5)
    V = lib.canonical(rng.standard_normal((300, g.dim(sc))))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    idx = _OrbitIndex(lib, tau=0.3)
    idx.add(V, 0)
    stored = set(zip(idx.i.tolist(), idx.g.tolist()))
    D = lib.canonical(rng.standard_normal((20, g.dim(sc))))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    for c in D:
        S = V @ lib.orbit_t(c).T                                  # (N, |G|) cosines
        close = np.argwhere(np.sqrt(np.maximum(0, 2 - 2 * S)) < 0.3 / 2 - 1e-9)
        assert all((int(i), int(gg)) in stored for i, gg in close)
    i, gg, sc_ = idx.query(D, 64)
    brute = D.astype(np.float32) @ idx.V.T
    ref = -np.sort(-brute, axis=1)[:, :64]
    assert np.allclose(sc_, ref, atol=1e-5)
    assert np.allclose(np.einsum("qkm,qm->qk", lib.sign[gg] * np.take_along_axis(
        V[i], lib.perm[gg], axis=2), D), sc_, atol=1e-5)          # (i, g) really scores sc_


def test_certify_batch_rigorous_option():
    """rigorous=True (Cholesky proof of lambda_max) stays valid and within 1e-6 of the default."""
    from batchnpa.builder import random_batch
    from batchnpa.certify import certify_batch
    from batchnpa.solvers import ADMMSettings, admm_numpy
    sc = I3322_SCENARIO
    ms = build_moment_structure(sc, "1+AB")
    C, off = objective_matrices(ms, random_batch(sc, 6, seed_base=5))
    res = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-6, check_every=10))
    fast = certify_batch(ms, C, off, res.dual_matrix, workers=1)["bound"]
    rig = certify_batch(ms, C, off, res.dual_matrix, workers=1, rigorous=True)["bound"]
    assert np.isfinite(rig).all()
    assert (rig >= fast - 1e-9).all() and (rig - fast).max() < 1e-6


def test_static_walls_hold_on_level_1AB_and_not_beyond():
    """The no-signalling and Tsirelson rows: counts, validity on solved moment matrices and
    strategies, and the CHSH value they give without any SDP."""
    from batchnpa.builder import chsh, i3322
    from batchnpa.solvers import ADMMSettings, admm_numpy
    N, h = g.static_walls(I3322_SCENARIO)
    assert N.shape == (36 + 72, 15) and len(np.unique(N, axis=0)) == 108
    assert ((g.deterministic_corr(I3322_SCENARIO) @ N.T) <= h).all()
    ms = build_moment_structure(I3322_SCENARIO, "1+AB")
    cg = np.concatenate([i3322()[None], correlator_marginal_batch(I3322_SCENARIO, 5, 1.0, seed_base=2)])
    C, off = objective_matrices(ms, cg)
    Z = admm_numpy.solve(ms, C, off, ADMMSettings(tol=1e-7, check_every=10)).X
    assert (g.corr_moments(ms, Z) @ N.T <= h + 1e-5).all()
    # level 1 violates positivity, so ns=False there
    ms1 = build_moment_structure(I3322_SCENARIO, "1")
    C1, o1 = objective_matrices(ms1, cg[:1])
    y1 = g.corr_moments(ms1, admm_numpy.solve(ms1, C1, o1, ADMMSettings(tol=1e-8, check_every=10)).X)
    assert (y1 @ N.T - h).max() > 1e-2
    d0, d, _ = g.cg_to_corr(CHSH_SCENARIO, chsh()[None])
    lib = Library.empty(CHSH_SCENARIO)
    u, cuts = lib.upper(d[0])
    assert cuts == 0 and 2 * np.sqrt(2) <= u + d0[0] <= 2 * np.sqrt(2) + 1e-12


def test_cascade_reaches_the_full_lp():
    """Adding rows block by block ends at the optimum over all rows."""
    from batchnpa.screen.library import _dual_simplex_cascade, _lp_alpha, _rigorous_U
    rng = np.random.default_rng(8)
    for _ in range(20):
        c, Ck = rng.standard_normal(15), rng.standard_normal((400, 15))
        bk = np.abs(Ck).sum(1) * rng.uniform(0.2, 1.0, 400)
        ref = _rigorous_U(c, Ck, bk, _lp_alpha(c, Ck, bk, "highs-ds"))
        a, rows = _dual_simplex_cascade(c, Ck, bk, [16, 64, 400])
        assert rows == 400 and abs(_rigorous_U(c, Ck, bk, a) - ref) < 1e-8 * (1 + abs(ref))


def test_interior_point_beyond_qubit_identities():
    """Level 3 needs strategies of dimension > 2 for a strictly feasible Gamma0."""
    ms = build_moment_structure(I3322_SCENARIO, "3")
    G0, mu = g.interior_point(ms)
    assert ms.n == 88 and mu > 1e-6 and g.affine_feasible(ms, G0[None])[0]


def test_walls_follow_the_level():
    """The no-signalling rows need every row A_x B_y; level 1 does not have them."""
    sc = I3322_SCENARIO
    for level, rows in ((None, 72), ("1", 72), (1, 72), ("1+AA", 72), ("1+AB", 108), ("2", 108), ("1+AB+AAB+ABB", 108)):
        assert len(Library.empty(sc, level=level, tau=None).N) == rows
    with pytest.raises(ValueError, match="level 1"):
        Library.empty(sc, level="1", static="ns+tsirelson")
    assert len(Library.empty(sc, level="2", static="tsirelson", tau=None).N) == 72


def test_level_1_screen_never_goes_below_the_level_1_value():
    from batchnpa.builder import correlator_marginal_batch, deterministic_points, objective_matrices
    from batchnpa.builder.objectives import cg_group_map
    from batchnpa.certify import certify_batch, certify_lower
    from batchnpa.solvers.ipm_native import make_ipm
    sc, ms = I3322_SCENARIO, build_moment_structure(I3322_SCENARIO, "1")
    s = make_ipm(ms, 1e-9)

    def level_1(cg):
        C, off = objective_matrices(ms, cg)
        r = s.solve(C, off)
        return certify_lower(ms, cg @ cg_group_map(ms), off, r.y, s.G0, s.mu0), certify_batch(ms, C, off, r.Y)["bound"]
    known, test = correlator_marginal_batch(sc, 512, 0.25, 1000), correlator_marginal_batch(sc, 60, 0.25, 900000)
    v = test @ deterministic_points(sc).T
    below = {}
    for level in ("1", "1+AB"):
        lib = Library.empty(sc, level=level)
        lib.add_cuts(known, level_1(known)[1])
        r = screen(lib, test, v.max(1), v.min(1), 1e-4, [256], rank_on_device=False)
        below[level] = int((r["upper"] < level_1(test)[0] - 1e-9).sum())
    assert below["1"] == 0 and below["1+AB"] > 5          # the second number shows that the test can fail
