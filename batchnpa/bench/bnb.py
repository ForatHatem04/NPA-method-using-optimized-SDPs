"""Branch and bound over moment subsets of fixed size k (PASC27 Phase 4(ii) test).

Problem: among the subsets S of the level-2 candidate words (NPA2 minus NPA1) with |S| = k,
find one minimising the relaxation value beta_S (moment matrix on level 1 ∪ S).

A node (In, Free) stands for all S with In ⊆ S ⊆ In ∪ Free, |S| = k. Adding rows can only
lower the value, so beta_S >= beta_{In ∪ Free} for every such S. Both sides are rigorous:

* node lower bound: the objective at the solver's primal point for In ∪ Free made exactly
  feasible (group means, then mixed with a strictly feasible Gamma0 under a Cholesky-proved
  lambda_min bound; same rule as the Phase 3 sound check), so it is <= beta_{In ∪ Free};
* incumbent: the certified dual bound (certify_batch) of a size-k subset, so it is
  >= beta of that subset.

A node is pruned when its lower bound >= the incumbent (no completion can beat it). The
search is depth first, include-first, branching on words in a fixed importance order (the
reverse of a greedy backward elimination, which also gives the starting incumbent). With a
time limit the run reports whether it closed, and otherwise the global gap between the
incumbent and the smallest lower bound among open nodes (an epsilon-optimality certificate).
Standalone; nothing here is used by the default pipelines.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..builder import build_moment_structure, objective_matrices
from ..builder.masks import restrict
from ..builder.operators import Scenario


class Evaluator:
    """Solve + certify the relaxation of a candidate subset (bitmask over candidates)."""

    def __init__(self, sc: Scenario, g: np.ndarray, solver="MOSEK", tol=1e-9):
        from ..solvers.reference import solver_kwargs
        self.L2 = build_moment_structure(sc, "2")
        self.n1 = 1 + sc.inputs_a * (sc.outputs_a - 1) + sc.inputs_b * (sc.outputs_b - 1)
        self.ncand = self.L2.n - self.n1
        self.g = np.asarray(g, dtype=np.float64)[None]
        self.solver, self.kwargs = solver, solver_kwargs(solver, 1, tol)
        self.cache: dict[int, tuple[float, float]] = {}
        self.solves = 0
        self.solve_s = 0.0

    def rows(self, mask: int):
        return np.array(list(range(self.n1)) + [self.n1 + i for i in range(self.ncand) if (mask >> i) & 1])

    def __call__(self, mask: int) -> tuple[float, float]:
        """(rigorous lower bound, certified upper bound) on beta of the subset."""
        if mask in self.cache:
            return self.cache[mask]
        import cvxpy as cp
        from ..certify.bounds import certify_batch
        from ..screen.geometry import interior_point
        from ..screen.rigor import lam_min_lower

        R = restrict(self.L2, self.rows(mask))
        C, off = objective_matrices(R, self.g)
        n = R.n
        X = cp.Variable((n, n), symmetric=True)
        psd = X >> 0
        cons, first = [psd], {}
        for i in range(n):
            for j in range(i, n):
                gi = int(R.cls[i, j])
                if R.fixed_mask[gi]:
                    cons.append(X[i, j] == R.fixed_vals[gi])
                elif gi in first:
                    cons.append(X[i, j] == X[first[gi]])
                else:
                    first[gi] = (i, j)
        prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(C[0], X)) + float(off[0])), cons)
        t0 = time.perf_counter()
        try:
            prob.solve(solver=self.solver, **self.kwargs)
        except Exception:  # noqa: BLE001 - a failed solve gives the trivial bounds
            pass
        self.solve_s += time.perf_counter() - t0
        self.solves += 1
        lo, up = -np.inf, np.inf
        if X.value is not None:
            Xv = 0.5 * (X.value + X.value.T)
            s = np.bincount(R.cls.ravel(), Xv.ravel(), R.G) / R.counts
            s[R.fixed_mask] = R.fixed_vals[R.fixed_mask]
            Xa = s[R.cls]
            lam = float(lam_min_lower(Xa[None])[0])
            G0, mu = interior_point(R)
            t = 0.0 if lam > 0 else min(1.0, -lam / (mu - lam) * (1 + 1e-6))
            lo = float((C[0] * ((1 - t) * Xa + t * G0)).sum() + off[0])
        if psd.dual_value is not None:
            Y = -np.asarray(psd.dual_value, dtype=np.float64)
            if np.isfinite(Y).all():
                up = float(certify_batch(R, C, off, Y[None], workers=1)["bound"][0])
        self.cache[mask] = (lo, up)
        return lo, up


def greedy_elimination(ev: Evaluator, k: int):
    """Backward elimination from all candidates down to k, removing at each step the word
    whose removal gives the smallest certified bound. Returns (subset mask, its upper bound,
    removal order)."""
    cur = (1 << ev.ncand) - 1
    order = []
    while bin(cur).count("1") > k:
        best = None
        for i in range(ev.ncand):
            if (cur >> i) & 1:
                up = ev(cur & ~(1 << i))[1]
                if best is None or up < best[0]:
                    best = (up, i)
        cur &= ~(1 << best[1])
        order.append(best[1])
    return cur, ev(cur)[1], order


def branch_and_bound(ev: Evaluator, k: int, time_limit: float, log=None, log_every=60.0):
    t0 = time.perf_counter()
    full = (1 << ev.ncand) - 1
    root_lo, root_up = ev(full)
    inc_mask, inc_up, removed = greedy_elimination(ev, k)
    kept = [i for i in range(ev.ncand) if i not in removed]
    order = kept + removed[::-1]          # most important (removed last / never) first
    t_greedy = time.perf_counter() - t0
    stats = {"k": k, "candidates": ev.ncand, "root_lower": root_lo, "root_upper": root_up,
             "greedy_upper": inc_up, "greedy_seconds": t_greedy,
             "nodes": 0, "pruned": 0, "leaves": 0, "incumbent_updates": 0}
    stack = [(0, 0, tuple(order))]        # (In mask, |In|, Free words in branching order)
    last = time.perf_counter()
    closed = True
    while stack:
        if time.perf_counter() - t0 > time_limit:
            closed = False
            break
        In, nin, free = stack.pop()
        stats["nodes"] += 1
        union = In
        for i in free:
            union |= 1 << i
        if nin + len(free) == k or nin == k:
            leaf = union if nin + len(free) == k else In
            stats["leaves"] += 1
            up = ev(leaf)[1]
            if up < inc_up:
                inc_up, inc_mask = up, leaf
                stats["incumbent_updates"] += 1
            continue
        lo = ev(union)[0]
        if lo >= inc_up:
            stats["pruned"] += 1
            continue
        w, rest = free[0], free[1:]
        if nin + len(rest) >= k:
            stack.append((In, nin, rest))                       # exclude w
        stack.append((In | (1 << w), nin + 1, rest))            # include w (explored first)
        if log and time.perf_counter() - last > log_every:
            last = time.perf_counter()
            log({**stats, "elapsed": last - t0, "open": len(stack), "incumbent": inc_up})
    open_lo = []
    for In, nin, free in stack:
        union = In
        for i in free:
            union |= 1 << i
        open_lo.append(ev.cache[union][0] if union in ev.cache else root_lo)
    stats.update({"closed": closed and not stack, "open_nodes": len(stack),
                  "incumbent_upper": inc_up, "incumbent_mask": inc_mask,
                  "incumbent_words": [i for i in range(ev.ncand) if (inc_mask >> i) & 1],
                  "global_lower": min([inc_up] + open_lo) if stack else inc_up,
                  "elapsed": time.perf_counter() - t0, "sdp_solves": ev.solves,
                  "sdp_seconds": ev.solve_s})
    stats["global_gap"] = stats["incumbent_upper"] - stats["global_lower"]
    return stats


def _job(args):
    name, q, k, limit, out = args
    from ..builder.objectives import _cg_index
    import warnings
    warnings.filterwarnings("ignore")
    sc = Scenario(4, 4, 2, 2)
    iA, iB, iAB = _cg_index(sc)
    g = np.zeros(sc.n_cg)
    for x, row in enumerate(q["d"]):
        for y, v in enumerate(row):
            g[iAB(x, y, 0, 0)] = v
    for x, v in enumerate(q["c"]):
        g[iA(x, 0)] = v
    for y, v in enumerate(q["e"]):
        g[iB(y, 0)] = v
    ev = Evaluator(sc, g)
    logf = Path(out) / f"{name}.log"

    def log(s):
        with open(logf, "a") as f:
            f.write(json.dumps(s) + "\n")

    st = branch_and_bound(ev, k, limit, log=log)
    st["name"] = name
    st["words"] = [" ".join(("A" if p == 0 else "B") + str(x) for p, x, _ in ev.L2.words[ev.n1 + i])
                   for i in range(ev.ncand)]
    (Path(out) / f"{name}.json").write_text(json.dumps(st, indent=1))
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inequalities", type=Path, default=Path("scripts/flora_crosscheck/ineq4422.json"))
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--hours", type=float, default=8.0, help="time limit per inequality")
    ap.add_argument("--out", type=Path, default=Path("results/pasc27/bnb"))
    a = ap.parse_args()
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor
    from ..solvers.reference import THREAD_ENV
    a.out.mkdir(parents=True, exist_ok=True)
    Q = {k: v for k, v in json.loads(a.inequalities.read_text()).items() if k != "source"}
    os.environ.update({k: "1" for k in THREAD_ENV})
    with ProcessPoolExecutor(len(Q), mp_context=mp.get_context("spawn")) as ex:
        for st in ex.map(_job, [(n, q, a.k, a.hours * 3600, str(a.out)) for n, q in Q.items()]):
            print(json.dumps({key: st[key] for key in ("name", "closed", "nodes", "pruned", "leaves",
                                                        "incumbent_upper", "global_lower", "global_gap",
                                                        "root_upper", "greedy_upper", "elapsed")}), flush=True)


if __name__ == "__main__":
    main()
