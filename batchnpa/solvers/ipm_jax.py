r"""The interior-point method in JAX, for accelerators.

Same mathematics as solvers.ipm and solvers.ipm_native (read those first): HKM direction, Mehrotra
predictor-corrector, SDPT3's step rule, and the primal-dual feasible start from the analytic center
of the shared feasible set. What is chosen for GPUs:

* The whole batch runs in one jitted while_loop of dense batched kernels, with no host
  synchronisation inside. Finished instances are frozen, and every instance returns its best
  iterate. The loop ends when a quarter of the batch is left; those instances are gathered into
  a batch of a quarter of the size and finished there.
* Schur matrix without scatter operations: with the entries of a group padded to a length g,
  T_l = X^-1[:, p_l] Z[q_l, :] is one batched (n x g)(g x n) product, and M_kl = sum over the
  entries of group k of T_l is a gather and a sum. Groups are sorted by size and padded within
  classes of similar size (padding all of them to the largest one costs 2 to 4 times more), and
  only the blocks on and below the diagonal are formed.
* Step lengths need few digits, so their eigenvalue is always computed in FP32: batched Jacobi for
  n <= 32 (ten times faster than FP64 on a T4), else a Lanczos run of 24 steps with full
  reorthogonalization, whose smallest Ritz value minus its residual is a good estimate from below.
  Neither is a guarantee. If an iterate leaves the cone, its Cholesky factorization fails and it is
  moved halfway back to the last one.
* Mixed precision (``single_gap`` > 0): the iteration runs in FP32 until the relative gap is below
  single_gap and continues in FP64 from its best iterate. The Newton right-hand side contains the
  full dual residual, so the rounding of the FP32 phase is removed by the next steps. Instances that
  do not converge from there (about one in a thousand) are solved again on the host in FP64.

Masked instances run in the full template (rows outside S are decoupled identity blocks), which
keeps one compiled shape for every row set. On a CPU use solvers.ipm_native.
"""
from __future__ import annotations

import time

import numpy as np

from ..builder.moment import MomentStructure
from ..certify.bounds import group_sums
from .ipm import IPMResult

JACOBI, LANCZOS = 32, 24                                    # largest n for Jacobi; Lanczos steps above
SHIFTS = 32                                                 # Sturm counts per multisection round
TAIL = 4                                                    # the last 1/TAIL of a batch is regrouped


def _size_classes(size: np.ndarray, most: int = 4) -> list:
    """Splits ascending group sizes into at most ``most`` ranges (a, b) with the least padding."""
    m = len(size)
    cuts = [0, *(np.flatnonzero(np.diff(size)) + 1).tolist(), m]          # only where the size changes
    best = {0: (0, [])}                                                   # end -> (cost, ranges)
    for _ in range(most):
        for b in cuts[:0:-1]:
            for a in cuts[: cuts.index(b)]:
                if a in best:
                    cost = best[a][0] + (b - a) * int(size[b - 1])
                    if b not in best or cost < best[b][0]:
                        best[b] = (cost, best[a][1] + [(a, b)])
    return best[m][1]


def _build(ms: MomentStructure, tol: float, max_iter: int, patience: int, dtype: str = "float64"):
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular

    n, single = ms.n, dtype == "float32"
    tiny, eps = (1e-30, 1e-6) if single else (1e-300, 1e-15)
    free = np.flatnonzero(~ms.fixed_mask)
    free = free[np.argsort(ms.counts[free], kind="stable")]        # groups by size
    m, g = len(free), int(ms.counts[free].max())
    col = np.full(ms.G, m)                                  # fixed groups -> dummy variable m
    col[free] = np.arange(m)
    c = col[ms.cls]
    flat = jnp.asarray(c.ravel())
    F0 = jnp.asarray(np.where(c == m, ms.fixed_vals[ms.cls], 0.0), dtype)
    ent = np.full((m, g), n * n)                            # entries of each group, padded
    for k in range(m):
        e = np.flatnonzero(c.ravel() == k)
        ent[k, : len(e)] = e
    classes = _size_classes(ms.counts[free])
    part = lambda a, b: ent[a:b, : int(ms.counts[free[b - 1]])]
    rows = [jnp.asarray(np.where(part(*q) < n * n, part(*q) // n, n)) for q in classes]     # index n: zeros
    cols = [jnp.asarray(np.where(part(*q) < n * n, part(*q) % n, n)) for q in classes]
    ents = [jnp.asarray(part(*q)) for q in classes]
    entj = jnp.asarray(ent)
    eye = jnp.eye(n, dtype=dtype)

    T = lambda A: jnp.swapaxes(A, -1, -2)
    sym = lambda A: 0.5 * (A + T(A))
    padz = lambda A: jnp.pad(A, ((0, 0), (0, 1)))
    total = lambda A: padz(A.reshape(A.shape[0], -1))[:, entj].sum(axis=2)
    matrix = lambda v: padz(v)[:, flat].reshape(-1, n, n)
    inv_lower = lambda L: solve_triangular(L, jnp.broadcast_to(eye, L.shape), lower=True)

    def schur(Xi, Z, unused):
        B = Xi.shape[0]
        Xp, Zp = jnp.pad(Xi, ((0, 0), (0, 0), (0, 1))), jnp.pad(Z, ((0, 0), (0, 1), (0, 0)))
        M = jnp.zeros((B, m, m), dtype)
        for u, (a, b) in enumerate(classes):
            A = Xp[:, :, rows[u]].transpose(0, 2, 1, 3)                                   # (B, m_u, n, g_u)
            P = jnp.pad((A @ Zp[:, cols[u]]).reshape(B, b - a, n * n), ((0, 0), (0, 0), (0, 1)))
            for (c, d), e in zip(classes[: u + 1], ents):                                 # classes of smaller groups
                block = P[:, :, e].sum(axis=3)
                if a == c:
                    M = M.at[:, a:b, a:b].set(sym(block))
                else:
                    M = M.at[:, a:b, c:d].set(block).at[:, c:d, a:b].set(T(block))
        i = jnp.arange(m)
        return M.at[:, i, i].set(jnp.where(unused, 1.0, M[:, i, i] * (1 + eps)))

    start = jnp.asarray(np.random.default_rng(0).standard_normal(n), jnp.float32)
    zeros = lambda *shape: jnp.zeros(shape, jnp.float32)

    def lanczos_min(S):
        """Smallest Ritz value minus its residual, for a batch of FP32 matrices of norm <= 1."""
        B = S.shape[0]
        v = jnp.broadcast_to(start / jnp.linalg.norm(start), (B, n))
        V = zeros(B, LANCZOS, n)
        al, be = zeros(B, LANCZOS), zeros(B, LANCZOS)

        def body(j, s):
            V, al, be, v = s
            V = V.at[:, j].set(v)
            u = jnp.einsum("bij,bj->bi", S, v)
            al = al.at[:, j].set((u * v).sum(1))
            for _ in range(2):                              # full reorthogonalization, twice
                u = u - jnp.einsum("bk,bki->bi", jnp.einsum("bki,bi->bk", V, u), V)
            b = jnp.linalg.norm(u, axis=1)
            # Krylov space exhausted (e.g. a small mask): stop there, do not normalize noise
            go = b > 3e-6
            return (V, al, be.at[:, j].set(jnp.where(go, b, 0.0)),
                    jnp.where(go[:, None], u / jnp.maximum(b, 1e-30)[:, None], 0.0))

        V, al, be, _ = jax.lax.fori_loop(0, LANCZOS, body, (V, al, be, v))
        # multisection on the tridiagonal matrix (Sturm counts), then the residual bound
        r = jnp.abs(be) + jnp.concatenate([zeros(B, 1), jnp.abs(be[:, :-1])], 1)
        lo, hi = (al - r).min(1), al.min(1)
        off = be[:, :-1] ** 2
        cuts = jnp.arange(1, SHIFTS + 1, dtype=jnp.float32) / (SHIFTS + 1)

        def negative(x):                                    # x (B, SHIFTS): is an eigenvalue below?
            def f(q, ab):
                q = ab[0][:, None] - x - ab[1][:, None] / jnp.where(q == 0, 1e-30, q)
                return q, q < 0
            q0 = al[:, :1] - x
            _, neg = jax.lax.scan(f, q0, (al[:, 1:].T, off.T))
            return (q0 < 0) | neg.any(0)

        def narrow(_, s):
            lo, hi = s
            x = lo[:, None] + (hi - lo)[:, None] * cuts
            neg = negative(x)
            return (jnp.where(neg, lo[:, None], x).max(1), jnp.where(neg, x, hi[:, None]).min(1))
        lo, hi = jax.lax.fori_loop(0, 4, narrow, (lo, hi))
        # last component of the Ritz vector, from the three-term recurrence
        th = 0.5 * (lo + hi)

        def rec(s, ab):
            y0, y1, nn = s
            a, b_prev, b = ab
            y2 = ((th - a) * y1 - b_prev * y0) / jnp.where(b == 0, 1e-30, b)
            big = jnp.maximum(jnp.abs(y2), 1.0)
            return (y1 / big, y2 / big, (nn + y1 ** 2) / big ** 2), None
        bp = jnp.concatenate([zeros(B, 1), be[:, :-1]], 1)
        (_, last, nn), _ = jax.lax.scan(rec, (zeros(B), zeros(B) + 1, zeros(B)),
                                        (al[:, :-1].T, bp[:, :-1].T, be[:, :-1].T))
        return th - be[:, -1] * jnp.abs(last) / jnp.sqrt(nn + last ** 2 + 1e-30)

    def lam_min(Pinv, D):
        """Smallest eigenvalue of Pinv D Pinv^T, from below up to FP32 rounding."""
        S = sym(Pinv @ D @ T(Pinv))
        size = jnp.sqrt((S ** 2).sum(axis=(1, 2))) + tiny
        S = (S / size[:, None, None]).astype(jnp.float32)
        lam = jnp.linalg.eigvalsh(S)[:, 0] if n <= JACOBI else lanczos_min(S)
        return (lam - 1e-6).astype(dtype) * size

    def max_step(Pinv, D):
        lam = lam_min(Pinv, D)
        return jnp.where(lam < 0, -1.0 / jnp.minimum(lam, -tiny), jnp.inf)

    def begin(w, y, mask):
        """Z = t X^-1 - C, dual feasible if y is the analytic center (no mask)."""
        M3 = mask[:, :, None] & mask[:, None, :]
        cnt = total(M3.astype(dtype))
        cut = lambda A: jnp.where(M3, A, 0.0)
        X = cut(F0 + matrix(y)) + jnp.where(M3, 0.0, eye)
        L = jnp.linalg.cholesky(X)
        C = cut(matrix(w / jnp.maximum(cnt, 1)))
        H = sym(T(L) @ C @ L)
        nrm = jnp.sqrt((H ** 2).sum(axis=(1, 2)) / n)
        t = jnp.maximum(-1.3 * lam_min(jnp.broadcast_to(eye, H.shape), -H), 0.3 * nrm + 1e-8)
        Li = inv_lower(L)
        return cut(sym(t[:, None, None] * (T(Li) @ Li) - C))

    def run(w, y, Z, mask, target, quorum):
        """Iterates until at most ``quorum`` instances are unfinished."""
        M3 = mask[:, :, None] & mask[:, None, :]
        pad = jnp.where(M3, 0.0, eye)                       # identity on the rows outside S
        size = mask.sum(axis=1).astype(dtype)
        unused = total(M3.astype(dtype)) == 0
        cut = lambda A: jnp.where(M3, A, 0.0)

        def cond(s):
            return (s["it"] <= max_iter) & (s["live"].sum() > quorum)

        def body(s):
            y, Z, live = s["y"], s["Z"], s["live"]
            X = cut(F0 + matrix(y)) + pad
            XZ = (X * Z).sum(axis=(1, 2))
            rd = jnp.abs(w + total(Z)).sum(axis=1)
            gp = (jnp.abs(XZ) + rd) / (1 + jnp.abs((w * y).sum(axis=1)))
            # the certificate moves the residual into Z, which can cost its smallest eigenvalue up to
            # rd in every direction; this matters just after the FP32 phase
            hit = (F0 * Z).sum(axis=(1, 2)) + (1 + size) * rd <= target
            Lx, Lz = jnp.linalg.cholesky(X), jnp.linalg.cholesky(Z + pad)
            inside = jnp.isfinite(Lx[:, -1, -1]) & jnp.isfinite(Lz[:, -1, -1])
            hit = hit & inside
            better = live & inside & ((gp < s["bg"]) | hit)
            by = jnp.where(better[:, None], y, s["by"])
            bZ = jnp.where(better[:, None, None], Z, s["bZ"])
            bg, bi = jnp.where(better, gp, s["bg"]), jnp.where(better, s["it"], s["bi"])
            Lx, Lz = (jnp.where(inside[:, None, None], A, eye) for A in (Lx, Lz))
            Lxi, Lzi = inv_lower(Lx), inv_lower(Lz)
            Xi = cut(T(Lxi) @ Lxi)
            Ls = jnp.linalg.cholesky(schur(Xi, Z, unused))
            ok = jnp.isfinite(Ls[:, -1, -1]) | ~inside
            reached = s["hit"] | (live & hit)
            live = live & ok & ~hit & (bg > tol) & (s["it"] - bi < patience)

            def sol(r):
                u = solve_triangular(Ls, r[:, :, None], lower=True)
                return solve_triangular(Ls, u, lower=True, trans=1)[:, :, 0]
            mu = XZ / size
            dX = cut(matrix(sol(w)))
            dZ = -Z - sym(Xi @ dX @ Z)
            ap, ad = jnp.minimum(1.0, max_step(Lxi, dX)), jnp.minimum(1.0, max_step(Lzi, dZ))
            aff = ((X + ap[:, None, None] * dX) * (Z + ad[:, None, None] * dZ)).sum(axis=(1, 2)) / size
            a = jnp.minimum(ap, ad)                         # solvers.ipm.centering_rule
            power, step = jnp.maximum(1.0, 3.0 * a ** 2), 0.9 + 0.09 * a
            sm = mu * jnp.clip((jnp.maximum(aff, 0) / mu) ** power, 1e-6, 1.0)
            H = sym(Xi @ dX @ dZ)
            dy = sol(w + sm[:, None] * total(Xi) - total(H))
            dX = cut(matrix(dy))
            dZ = sm[:, None, None] * Xi - Z - sym(Xi @ dX @ Z) - H
            ap = jnp.minimum(1.0, step * max_step(Lxi, dX))
            ad = jnp.minimum(1.0, step * max_step(Lzi, dZ))
            yn, Zn = y + ap[:, None] * dy, cut(sym(Z + ad[:, None, None] * dZ))
            # outside the cone: halfway back to the last iterate inside
            yn = jnp.where(inside[:, None], yn, 0.5 * (y + s["yp"]))
            Zn = jnp.where(inside[:, None, None], Zn, 0.5 * (Z + s["Zp"]))
            yp = jnp.where(inside[:, None], y, s["yp"])
            Zp = jnp.where(inside[:, None, None], Z, s["Zp"])
            return {"y": jnp.where(live[:, None], yn, y), "Z": jnp.where(live[:, None, None], Zn, Z),
                    "by": by, "bZ": bZ, "bg": bg, "bi": bi, "live": live, "hit": reached, "it": s["it"] + 1,
                    "yp": yp, "Zp": Zp}

        B = w.shape[0]
        s = {"y": y, "Z": Z, "by": y, "bZ": Z, "bg": jnp.full(B, jnp.inf, dtype), "bi": jnp.zeros(B, int),
             "live": jnp.ones(B, bool), "hit": jnp.zeros(B, bool), "it": 0, "yp": y, "Zp": Z}
        s = jax.lax.while_loop(cond, body, s)
        return s["by"], s["bZ"], s["bg"], s["bi"], s["hit"], s["live"]

    widest = max((b - a) * (n * n + 2 * n * int(ms.counts[free[b - 1]])) for a, b in classes)
    return jax.jit(begin), jax.jit(run), free, 8 * (widest + 2 * m * m)


class BatchedIPMJax:
    """Same interface as solvers.ipm_native.NativeIPM.solve. Needs jax_enable_x64."""

    def __init__(self, ms: MomentStructure, tol: float = 1e-8, max_iter: int = 40, patience: int = 3,
                 batch: int | None = None, device=None, single_gap: float | None = None):
        """batch: instances per device call (default: as many as fit into about 2 GB).
        single_gap: relative gap at which FP32 hands over to FP64; 0: FP64 only. Default: 1e-2 on
        accelerators for n <= 32 (17 to 28 % faster on a T4), else 0 (28 % slower at n = 52)."""
        import jax
        if not jax.config.jax_enable_x64:
            raise RuntimeError("the interior-point solver needs FP64: "
                               "jax.config.update('jax_enable_x64', True)")
        from ..screen.geometry import interior_point
        from .ipm_native import analytic_center
        self.ms, self.tol, self.device, self._host = ms, tol, device, None
        self.G0, self.mu0 = interior_point(ms)
        self.g0 = np.zeros(ms.G)
        self.g0[ms.cls.ravel()] = self.G0.ravel()
        self.center, _ = analytic_center(ms, self.G0)
        if single_gap is None:
            single_gap = 0.0 if (device or jax.devices()[0]).platform == "cpu" or ms.n > JACOBI else 1e-2
        self.single_gap = single_gap
        self._begin, self._run, self.free, per_instance = _build(ms, tol, max_iter, patience)
        self._run32 = _build(ms, single_gap, max_iter, 2, "float32")[1] if single_gap > 0 else None
        cap = 4096 if (device or jax.devices()[0]).platform == "cpu" else 16384
        self.batch = batch or max(1, min(cap, int(2e9 // per_instance)))

    def solve(self, C: np.ndarray, offset=None, mask: np.ndarray | None = None, target=None) -> IPMResult:
        import jax
        ms, B = self.ms, len(C)
        t0 = time.perf_counter()
        offset = np.zeros(B) if offset is None else np.broadcast_to(np.asarray(offset, float), (B,))
        w = group_sums(ms, np.asarray(C, dtype=np.float64))[:, self.free]
        mask = np.ones((B, ms.n), bool) if mask is None else np.asarray(mask, bool)
        M3 = mask[:, :, None] & mask[:, None, :]
        if np.any((group_sums(ms, M3.astype(float))[:, self.free] == 0) & (w != 0)):
            raise ValueError("the objective uses a moment outside the masked block")
        scale = np.maximum(np.abs(w).max(axis=1), 1e-300)
        ws = w / scale[:, None]
        if target is None:
            tg = np.full(B, -np.inf)
        else:                                                # leave room for the certificate's slack
            tg = np.asarray(target, dtype=np.float64) - offset
            tg = (tg - 1e-10 * (1 + np.abs(tg))) / scale
        y0 = np.tile(self.center[self.free], (B, 1))
        put = (lambda a: jax.device_put(a, self.device)) if self.device is not None else jax.numpy.asarray
        P = min(self.batch, B)
        Q = P // TAIL if P >= 64 else 0                          # unfinished instances left for later
        yb, Zb = np.empty((B, len(self.free))), np.empty((B, ms.n, ms.n))
        gap, it, it32 = np.full(B, np.inf), np.zeros(B, int), np.zeros(B, int)
        hit, live = np.zeros(B, bool), np.zeros(B, bool)
        f32 = lambda a: a.astype("float32")
        stage, last = {}, [time.perf_counter()]
        stage["prepare"] = last[0] - t0

        def clock(name):
            now = time.perf_counter()
            stage[name] = stage.get(name, 0.0) + now - last[0]
            last[0] = now

        def chunks(ids, size):                                   # the last one is padded: one shape
            for s in range(0, len(ids), size):
                part = ids[s: s + size]
                yield part, np.pad(part, (0, size - len(part)), mode="edge")

        def store(part, r, steps32=None, keep=None):
            """Write the results of a call back; keep: only where they improve."""
            y1, Z1, g1, i1, h1, l1 = (np.asarray(a)[: len(part)] for a in r)
            new = np.ones(len(part), bool) if keep is None else (g1 < gap[part]) | h1
            q = part[new]
            yb[q], Zb[q], gap[q], hit[q] = y1[new], Z1[new], g1[new], h1[new]
            it[part] += i1
            live[part] = l1
            if steps32 is not None:
                it32[part] = np.asarray(steps32)[: len(part)]
                it[part] += it32[part]

        for part, idx in chunks(np.arange(B), P):
            wj, y1, mj, tj = put(ws[idx]), put(y0[idx]), put(mask[idx]), put(tg[idx])
            Z1, i32 = self._begin(wj, y1, mj), None
            if self._run32 is not None:
                y32, Z32, g32, i32, _, _ = self._run32(f32(wj), f32(y1), f32(Z1), mj,
                                                       jax.numpy.full(P, -np.inf, "float32"), Q // 4)
                good = g32 < 0.1                                 # else stalled early: start over
                y1 = jax.numpy.where(good[:, None], y32, y1)
                Z1 = jax.numpy.where(good[:, None, None], Z32, Z1)
                Z1.block_until_ready()
                clock("fp32")
            store(part, self._run(wj, y1, Z1, mj, tj, Q), i32)
            clock("fp64")
        for part, idx in chunks(np.flatnonzero(~((gap <= self.tol) | hit) & live), Q or P):         # the tail
            store(part, self._run(put(ws[idx]), put(yb[idx]), put(Zb[idx]), put(mask[idx]), put(tg[idx]), 0), keep=True)
        clock("tail")
        failed = np.flatnonzero(~((gap <= self.tol) | hit))
        if len(failed):                                          # a few: not worth another device batch
            from .ipm_native import make_ipm
            if self._host is None:
                self._host = make_ipm(ms, self.tol)
            Cs = np.where(ms.fixed_mask, 0.0, 1.0 / np.maximum(ms.counts, 1))
            wf = np.zeros((len(failed), ms.G))
            wf[:, self.free] = ws[failed]
            q = self._host.solve((wf * Cs)[:, ms.cls], mask=mask[failed])
            take = q.gap < gap[failed]
            k = failed[take]
            yb[k], Zb[k], gap[k] = q.y[take][:, self.free], -q.Y[take], q.gap[take]
            it[failed] += q.iters
        clock("host")
        y = np.tile(np.where(ms.fixed_mask, ms.fixed_vals, self.g0), (B, 1))
        y[:, self.free] = yb
        return IPMResult(y=y, Y=-Zb * scale[:, None, None], value=(w * yb).sum(axis=1) + offset,
                         iters=it, converged=(gap <= self.tol) | hit, gap=gap,
                         solve_time=time.perf_counter() - t0,
                         meta={"backend": "jax-ipm", "tol": self.tol, "batch": P, "single_gap": self.single_gap,
                               "iters_fp32": it32, "stage_s": stage, "on_host": len(failed), "target_reached": hit,
                               "device": str(self.device or jax.devices()[0])})
