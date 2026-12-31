"""Outward decisions, mask checks, closed-form duals, chain strategies, native certificates, and the
third-order start and Nesterov-Todd direction of the native solver."""
from fractions import Fraction

import numpy as np
import pytest

from batchnpa import native
from batchnpa.builder import (I3322_SCENARIO as sc, build_moment_structure, correlator_marginal_batch,
                              deterministic_points, i3322, level_mask, objective_matrices, random_batch)
from batchnpa.builder.objectives import cg_group_map
from batchnpa.certify import certified_upper, certify_batch, certify_interval
from batchnpa.certify.decide import compare, local_range
from batchnpa.screen import chain, flow
from batchnpa.screen.geometry import cg_to_corr
from batchnpa.screen.seesaw import proven_lower, seesaw_native

D = deterministic_points(sc)
needs_native = pytest.mark.skipif(not native.available(), reason="no C compiler")


def rows(n, seed=0):
    return np.concatenate([correlator_marginal_batch(sc, n, 0.25, seed), random_batch(sc, n, seed)])


# ---------------------------------------------------------------- decisions
def test_local_range_encloses_the_exact_numbers():
    cg = np.concatenate([rows(40), i3322()[None], rows(5) * 1e-300, rows(5) * 1e150])
    R = local_range(cg, D, 1e-4)
    for k, c in enumerate(cg):
        v = [sum(Fraction(float(x)) * int(y) for x, y in zip(c, p)) for p in D]
        top, span = max(v), max(v) - min(v)
        assert Fraction(float(R.lo[k])) <= top <= Fraction(float(R.hi[k]))
        assert Fraction(float(R.eps_lo[k])) <= span / 10000 <= Fraction(float(R.eps_hi[k]))
    assert (R.hi - R.lo <= 1e-12 * np.abs(cg).sum(1)).all()


def test_decisions_at_the_boundary():
    R = local_range(i3322()[None], D)
    e, one = R.eps_lo[0], np.array([0.0])
    assert R.settled(one, np.nextafter(e, 0) * (1 - 1e-15)) and not R.settled(one, np.nextafter(R.eps_hi, 1))
    lo, up = np.array([R.hi[0] + 2 * R.eps_hi[0]]), np.array([1.0])
    assert R.advantage(lo, up)[0] == 1 and R.advantage(R.lo, R.lo + 0.5 * e)[0] == -1
    assert R.advantage(R.lo, up)[0] == 0                                  # a wide interval decides nothing
    # settled and undecided at once: the interval straddles the threshold
    a, b = R.hi + 0.7 * R.eps_hi, R.hi + 1.3 * R.eps_hi
    assert R.settled(a, b)[0] and R.advantage(a, b)[0] == 0
    assert compare(one, one, one, one, R)[0] == -1 and compare(up, up, one, one, R)[0] == 1
    assert compare(one, up, one, up, R)[0] == 0


def test_constants_and_bad_input():
    c = np.zeros((3, 16))
    c[:, 0] = [2.5, 1.0, 1.0]
    c[1, 3], c[2, 3] = np.nan, np.inf
    R = local_range(c, D)
    assert R.lo[0] == R.hi[0] == 2.5 and R.settled(2.5 * np.ones(3), 2.5 * np.ones(3)).tolist() == [True, False, False]
    assert (R.advantage(np.zeros(3), 9 * np.ones(3))[1:] == 0).all()


def test_certificates_refuse_row_sets_without_a_proof():
    ms = build_moment_structure(sc, "2")
    C, off = objective_matrices(ms, rows(2))
    Y = -np.tile(np.eye(ms.n), (4, 1, 1))
    good = np.tile(level_mask(ms, "1+AB"), (4, 1))
    assert np.isfinite(certify_batch(ms, C, off, Y, mask=good)["bound"]).all()
    no_identity, orphan, unused = good.copy(), good.copy(), good.copy()
    no_identity[1, 0] = False
    orphan[2] = False
    orphan[2, [0, ms.n - 1]] = True                                       # A_i A_j without A_j
    unused[3, 7:] = False
    unused[3, 1] = False                                                  # <A_0> and <A_0 B_y> have no entry
    for bad in (no_identity, orphan, unused):
        with pytest.raises(ValueError):
            certify_batch(ms, C, off, Y, mask=bad)


@needs_native
def test_native_certificate_equals_numpy():
    from batchnpa.solvers.ipm_native import NativeIPM
    rng = np.random.default_rng(3)
    for level in ("1", "1+AB", "2"):
        ms = build_moment_structure(sc, level)
        cg = rows(40)
        C, off = objective_matrices(ms, cg)
        off = off + rng.normal(size=len(off))
        Y = NativeIPM(ms).solve(C, off).Y
        for q in (Y, Y + 1e-3 * rng.normal(size=Y.shape), -Y, 0 * Y, Y * 1e300, np.where(rng.random(Y.shape) < 1e-3, np.nan, Y)):
            with np.errstate(all="ignore"):
                a, b = certified_upper(ms, C, off, q), certify_batch(ms, C, off, q)["bound"]
            f = np.isfinite(b)
            assert np.array_equal(f, np.isfinite(a)) and np.allclose(a[f], b[f], rtol=1e-12, atol=1e-10)


# ---------------------------------------------------------------- closed form
def test_projector_rows_are_projectors():
    """Every T_r takes only the values 0 and 1 on deterministic points, and T_r T_r^T has the same moments."""
    T = flow.projector_rows()
    v = np.einsum("vrk,nk->vrn", T, D)
    assert set(np.unique(v)) == {0.0, 1.0} and set(np.unique(T)) <= {-1.0, 0.0, 1.0}
    ms = build_moment_structure(sc, "1+AB")
    cg = rows(3)
    best, w = flow.weights(cg)
    assert (w >= 0).all()
    from batchnpa.certify.bounds import group_sums
    t = T[best[0]]
    G = group_sums(ms, np.einsum("ri,rj->rij", t, t))                      # the squares, moment by moment
    lin = t @ cg_group_map(ms)
    lin[:, ms.cls[0, 0]] = t[:, 0]
    assert np.array_equal(G, lin)


def test_closed_form_agrees_with_the_matrix_certificate():
    ms = build_moment_structure(sc, "1+AB")
    cg = np.concatenate([rows(1500), i3322()[None]])
    R = local_range(cg, D)
    u, ref = flow.upper(cg), flow.upper_numpy(cg)
    C, off = objective_matrices(ms, cg)
    mat = certify_batch(ms, C, off, flow.dual_matrix(ms, cg))["bound"]
    hit = R.settled(R.lo, u)
    assert np.array_equal(hit, R.settled(R.lo, ref)) and np.array_equal(hit, R.settled(R.lo, mat))
    assert 0.5 < hit.mean() < 0.7 and not hit[-1]                          # I3322 has a no-signalling advantage
    assert (u >= R.lo).all() and np.abs(u - ref)[hit].max() < 1e-11


def test_closed_form_finds_every_no_signalling_optimum():
    """A miss means that a no-signalling box beats the local bound: compare with the linear program."""
    from scipy.optimize import linprog
    cg = rows(60, 500)
    R = local_range(cg, D)
    hit = R.settled(R.lo, flow.upper(cg))
    A, b = [], []
    for i in range(3):
        for j in range(3):
            a, q, m = np.zeros(15), np.zeros(15), np.zeros(15)
            a[i], q[3 + j], m[6 + 3 * i + j] = 1, 1, 1
            A += [-m, m - a, m - q, a + q - m]
            b += [0, 0, 0, 1]
    for k, c in enumerate(cg):
        ns = c[0] - linprog(-c[1:], A_ub=np.array(A), b_ub=b, bounds=(0, 1)).fun
        assert hit[k] == (ns <= R.lo[k] + R.eps_lo[k])


def test_closed_form_bad_input():
    c = np.tile(i3322(), (3, 1))
    c[0, 5], c[1, 9] = np.nan, np.inf
    u = flow.upper(c)
    assert np.isinf(u[:2]).all() and np.isfinite(u[2])
    with pytest.raises(ValueError):
        flow.upper(np.zeros((1, 9)))


# ---------------------------------------------------------------- strategies
def test_chain_gives_i3322_beyond_qubits():
    P, S, v = chain.chain(12)
    assert v > 0.2466 and np.abs(S @ S - np.eye(12)).max() < 1e-12 and abs((P * P).sum() - 1) < 1e-12
    P, S, v = chain.chain(40)
    low, _, _ = proven_lower(sc, i3322()[None], P[None], S[None, :3], S[None, 3:])
    assert 0.250709 < low[0] <= v < 0.2508756                              # the certified level-3 bound


def test_polish_never_loses_and_is_independent_of_batching():
    cg = rows(6, 40)
    d = cg_to_corr(sc, cg)[1]
    w = chain.ranked(d, (0,))[:, 0]
    P, A, B = chain.start(w, 6)
    val = [chain.polish(d, P, A, B, k)[3] for k in (1, 5, 30)]
    assert (val[1] >= val[0] - 1e-12).all() and (val[2] >= val[1] - 1e-12).all()
    a = chain.chain_search(cg, 6, (0, 1), 20, threads=3)
    b = chain.chain_search(cg[::-1], 6, (0, 1), 20, threads=1)
    assert np.allclose(a[0], b[0][::-1], atol=1e-9)
    ms = build_moment_structure(sc, "2")
    from batchnpa.solvers.ipm_native import make_ipm
    C, off = objective_matrices(ms, cg)
    assert (a[0] <= certify_batch(ms, C, off, make_ipm(ms).solve(C, off).Y)["bound"]).all()


def test_error_bound_of_large_strategies_against_exact_arithmetic():
    """The point of a d = 16 strategy, recomputed in rational arithmetic from the stored numbers."""
    from batchnpa.screen.seesaw import _norm_excess, strategy_points
    P, A, B = chain.start(np.array([5]), 16)
    y, e = strategy_points(P, A, B)
    A, B = (0.5 * (M + np.swapaxes(M, -1, -2)) for M in (A, B))
    s = 1 + Fraction(float(max(_norm_excess(A).max(), _norm_excess(B).max())))
    F = lambda M: [[Fraction(float(x)) for x in r] for r in M]
    p = [Fraction(float(x)) for x in np.diag(P[0])]
    n2 = sum(x * x for x in p)
    fa, fb = [F(M) for M in A[0]], [F(M) for M in B[0]]
    r = range(16)
    ex = [sum(p[i] * p[i] * M[i][i] for i in r) / n2 / s for M in fa + fb]
    ex += [sum(p[i] * p[j] * M[i][j] * N[i][j] for i in r for j in r) / n2 / s ** 2 for M in fa for N in fb]
    assert max(abs(x - Fraction(float(v))) for x, v in zip(ex, y[0])) <= Fraction(float(e[0])) and e[0] < 1e-9


@needs_native
def test_random_starts_follow_the_id():
    d = cg_to_corr(sc, rows(20, 7))[1]
    ids = np.arange(40, dtype=np.uint64) + 10 ** 6
    ref = seesaw_native(sc, d, 2, 3, 20, seed=5, ids=ids)
    q = np.random.default_rng(0).permutation(40)[:17]
    out = seesaw_native(sc, d[q], 2, 3, 20, seed=5, ids=ids[q], threads=2)
    assert all(np.array_equal(a[q], b) for a, b in zip(ref, out))
    assert not np.array_equal(seesaw_native(sc, d[q], 2, 3, 20, seed=5)[0], out[0])


# ---------------------------------------------------------------- solver
@needs_native
@pytest.mark.parametrize("level", ["1", "1+AB", "2", "1+AB+AAB+ABB"])
def test_all_variants_of_the_solver_agree(level):
    from batchnpa.solvers.ipm_native import NativeIPM
    ms = build_moment_structure(sc, level)
    cg = np.concatenate([rows(12 if ms.n < 40 else 3, 90), i3322()[None]])
    C, off = objective_matrices(ms, cg)
    w = cg @ cg_group_map(ms)
    lo, up, it = [], [], []
    for kw in (dict(direction="hkm", series=False, single_gap=0.0), dict(direction="hkm"), dict(direction="nt"),
               dict(direction="nt", single_gap=0.0), {}):
        s = NativeIPM(ms, 1e-8, **kw)
        r = s.solve(C, off)
        a, b = certify_interval(ms, C, w, off, r.y, r.Y, s.G0, s.mu0)
        assert (b - a < 1e-6).all() and r.converged.all()
        lo.append(a), up.append(b), it.append(r.iters.mean())
    assert (np.max(lo, 0) <= np.min(up, 0)).all()
    assert it[-1] < it[0] - 0.5                                            # the start saves steps


@needs_native
def test_start_ignores_order_and_masks_keep_the_old_path():
    from batchnpa.solvers.ipm_native import NativeIPM
    ms = build_moment_structure(sc, "2")
    cg = rows(4, 11)
    C, off = objective_matrices(ms, cg)
    s = NativeIPM(ms, 1e-9)
    assert np.array_equal(np.sort(s.hgrp), np.flatnonzero(~ms.fixed_mask))
    full = s.solve(C, off, mask=np.ones((8, ms.n), bool))
    assert np.allclose(full.value, s.solve(C, off).value, atol=1e-7)
    m = np.tile(level_mask(ms, "1+AB"), (8, 1))
    ms1 = build_moment_structure(sc, "1+AB")
    C1, off1 = objective_matrices(ms1, cg)
    assert np.allclose(s.solve(C, off, mask=m).value, NativeIPM(ms1, 1e-9).solve(C1, off1).value, atol=1e-7)
    zero = s.solve(0 * C, off)                                             # nothing to optimize
    assert np.allclose(zero.value, off, atol=1e-7)


@pytest.mark.parametrize("level,closed", [("1", True), ("1+AB", True), ("2", True), ("1+AB+AAB+ABB", False)])
def test_center_in_closed_form(level, closed):
    from batchnpa.builder import CGLMP3_SCENARIO, CHSH_SCENARIO
    from batchnpa.screen.geometry import interior_point
    from batchnpa.solvers.ipm_native import analytic_center, exact_center
    for s in (sc, CHSH_SCENARIO):
        ms = build_moment_structure(s, level)
        y = exact_center(ms)
        assert (y is not None) == closed
        if closed:
            assert np.abs(y - analytic_center(ms, interior_point(ms)[0])[0]).max() < 1e-9
    assert exact_center(build_moment_structure(CGLMP3_SCENARIO, "1+AB")) is None


@needs_native
def test_warm_start_from_a_given_pair():
    from batchnpa.solvers.ipm_native import NativeIPM
    ms = build_moment_structure(sc, "1+AB")
    cg = rows(4, 3)
    C, off = objective_matrices(ms, cg)
    s = NativeIPM(ms, 1e-9)
    ref = s.solve(C, off)
    X = np.linalg.inv(s.center[ms.cls])
    t = 2 * np.abs(np.linalg.eigvalsh(C)).max(1) / np.linalg.eigvalsh(X)[0]
    y, Z = np.tile(s.center, (8, 1)), t[:, None, None] * X - C
    Z[3] = np.nan                                                          # this one uses the built-in start
    r = s.solve(C, off, start=(y, Z))
    assert r.converged.all() and np.allclose(r.value, ref.value, atol=1e-7)


@needs_native
def test_atlas_pipeline(tmp_path):
    from batchnpa.bench import atlas
    a = atlas.main(["--n", "1500", "--chunk", "700", "--no-walls", "--truth", "--out", str(tmp_path), "--label", "a"])
    b = atlas.main(["--n", "1500", "--chunk", "1500", "--no-walls", "--workers", "3", "--out", str(tmp_path), "--label", "b"])
    c = atlas.main(["--n", "500", "--seed", "700", "--no-walls", "--schedule", "round1", "--out", str(tmp_path), "--label", "c"])
    assert a["truth"]["contradictions"] == a["truth"]["wrong_no_advantage_labels"] == a["contradictions"] == 0
    assert a["fraction_open"]["count"] == 0 and all(s["stage"] != "open" for s in a["seeds"])
    za, zb, zc = (np.load(tmp_path / f"{k}.npz") for k in "abc")
    for k in ("lower", "stage", "strategy_dimension"):                     # chunks and threads change nothing
        assert np.array_equal(za[k], zb[k])
    assert np.array_equal(za["local"][700:1200], zc["local"])              # ids are seeds
    assert (np.maximum(za["lower"][700:1200], zc["lower"]) <= np.minimum(za["upper"][700:1200], zc["upper"])).all()
    assert c["closed_form"] is False and c["instances_per_stage"]["sdp_1AB"] == 500


# ---------------------------------------------------------------- the row theorem and the exact proofs
def _load(name):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "proofs"
    spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, root


@needs_native
def test_core_of_i3322_and_the_lattice_table(tmp_path):
    """24 programs say the same as the table of all 2^21 subsets, and a fresh witness passes the checker."""
    import json
    from pathlib import Path

    from batchnpa.lattice.deletion import DeletionTest, witness
    ms = build_moment_structure(sc, "2")
    T = DeletionTest(ms)
    c = T.cores(i3322()[None], 1e-7)[0]
    assert c.status == "core" and len(c.rows) == 16 and 2.08e-5 < c.margin < 2.09e-5
    bits = sum(1 << int(np.flatnonzero(T.cand == r)[0]) for r in c.rows)
    table = Path(__file__).resolve().parents[1] / "results/pasc27/lattice/lattice.npz"
    if table.exists():
        with np.load(table) as z:
            good, sup = z["upper"] <= c.full[0] + 1e-7, z["lower"] > c.full[1] + 1e-7
            assert (good | sup).all() and good.any()                           # one representative per orbit
            from batchnpa.lattice.symmetry import apply_action, row_action, stabilizer
            has = np.zeros(len(good), bool)
            for p in row_action(ms, stabilizer(ms, i3322())):
                has |= (apply_action(p, z["bits"]).astype(np.int64) & bits) == bits
            assert np.array_equal(has, good)
    f = tmp_path / "w.json"
    d = witness(T, i3322(), c)
    f.write_text(json.dumps(d))
    check, _ = _load("verify_core")
    check.main(f)
    d["without"]["A2B0"][3][4] += 1                                           # any tampering is noticed
    f.write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        check.main(f)


@needs_native
def test_no_single_smallest_set_is_reported_as_such():
    from batchnpa.lattice.deletion import DeletionTest
    T = DeletionTest(build_moment_structure(sc, "2"))
    cg = correlator_marginal_batch(sc, 40, 0.25)
    c = T.cores(cg, local_range(cg, D).eps_lo)
    assert {x.status for x in c} == {"core", "none"}
    for x in c:                                                                # deletions never lower the value
        assert (x.deletion[:, 1] >= x.full[0]).all() and x.base[1] >= x.full[0]


def test_shipped_proofs():
    check, root = _load("verify_core")
    check.main(root / "i3322_core.json")
    check, root = _load("verify_tail")
    assert len(check.main(root / "atlas_tail.npz")) == 88


def test_tail_checker_rejects_wrong_data(tmp_path):
    check, root = _load("verify_tail")
    with np.load(root / "atlas_tail.npz") as z:
        d = {k: z[k] for k in z.files if k in ("names", "rows88", "c0", "F0", "p0", "M0")}
    d["names"] = d["names"][:1]
    f = tmp_path / "t.npz"

    def run(**change):
        np.savez(f, **{**d, **change})
        return check.main(f)
    assert len(run()) == 1
    M, F, c = d["M0"].copy(), d["F0"].copy(), d["c0"].copy()
    M[0] = M[0] * 1.001                                                       # norm above 1
    F[0, 0] += 1 << 40
    c[3] = str(int(c[3]) * 2)
    for bad in ({"M0": M}, {"F0": F}, {"c0": c}, {"rows88": np.roll(d["rows88"], 1)}):
        with pytest.raises(AssertionError):
            run(**bad)
