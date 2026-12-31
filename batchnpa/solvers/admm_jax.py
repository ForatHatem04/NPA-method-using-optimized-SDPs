"""Batched ADMM in JAX with compaction, multi-device sharding and an eigh fallback.

Layout: a fixed number P of device *slots*, each holding one instance as
(n, n) arrays. One jit-compiled kernel advances every slot by ``check_every``
ADMM iterations; the host then reads the per-slot ``done`` flags.

* Masking (``settings.slots=None``): P = batch size. Finished instances stay
  frozen in their slots until the whole batch is done.
* Compaction (``settings.slots=P``): once at least ``refill_frac * P`` slots
  have finished, their results are copied out and queued instances take the
  slots. The device keeps working on unfinished instances instead of waiting
  for the slowest one.

Every instance carries its own iteration count, so the rho schedule
(rebalancing at iteration counts whose spacing doubles) is applied per
instance. This matches the NumPy reference, where all instances start
together.

Eviction (every projection, so eigh and polynomial runs are treated alike): an
instance that stalls, or is not converged after ``fallback_after`` iterations,
leaves the batch and is finished by ``settings.rescue``:

* ``"eigh"``: an eigh solver continues from its current (X, Z, U, rho,
  iteration count) in a small batch after the main one. Polynomial projections
  need this (they can stall when eigenvalues sit in the filter's flat band); for
  an eigh run it only moves stragglers to a smaller, cheaper batch.
* ``"MOSEK"``/``"CLARABEL"``/``"SCS"``: an interior-point solve in a pool of
  single-threaded worker processes, submitted as soon as the instance is
  evicted, so it overlaps the rest of the batch. On CPU this removes the slow
  tail: an interior-point method needs a few dozen iterations whatever the
  instance, while ADMM's slowest instances need 10-40x the median. Its dual
  matrix is certified like any other.

The structure is baked into the kernels as constants, so one ``BatchedADMM``
is built per scenario/level and reused. Kernels are compiled ahead of time per
slot count, and compilation is timed separately.

Robustness: a slot whose residuals become non-finite (a diverged low-precision
iterate) is marked done at once. With a polynomial projection it is restarted
from scratch by the eigh rescue solver; with eigh its certified bound is +inf.

Early stop (``cert_every``): active instances are certified on CPU threads
while the device keeps iterating; an instance whose certified bound already
meets its target (or is within ``cert_gap`` of its primal estimate) stops
without reaching the residual tolerance. This removes most of the slow tail when
only a good-enough bound is needed (census screening).
"""
from __future__ import annotations

import dataclasses
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from ..builder.moment import MomentStructure
from .admm_numpy import objective_scale
from .common import ADMMResult, ADMMSettings, auto_slots


def adapt_points(check_every: int, growth: float, max_iter: int) -> np.ndarray:
    """Iteration counts at which rho is rebalanced (identical to the NumPy backend)."""
    pts, nxt, interval, k = [], check_every, float(check_every), check_every
    while k <= max_iter:
        if k >= nxt:
            pts.append(k)
            interval *= growth
            nxt = k + int(round(interval))
        k += check_every
    return np.array(pts or [-1], dtype=np.int32)


def lift_state(small: MomentStructure, big: MomentStructure, res: ADMMResult, ids=None,
               keep_rho: bool = False, rho0: float = 0.25) -> dict:
    """Start state for ``big`` from a solution on ``small`` (words of small within big).

    X = Z take every moment known at the small level and the strictly feasible Gamma0 for
    the new ones; the dual matrix Y = scale rho U is padded with zeros, which keeps it dual
    feasible: a zero row and column does not change <Y, X> or lambda_max(Y) > 0. So the
    certified bound of the start state equals the small level's bound."""
    from ..screen.geometry import interior_point
    ids = np.arange(len(res.rho)) if ids is None else np.asarray(ids)
    rows = np.array([big.words.index(w) for w in small.words])
    g0 = np.zeros(big.G)
    g0[big.cls.ravel()] = interior_point(big)[0].ravel()
    first = np.unique(small.cls.ravel(), return_index=True)[1]          # one entry per group
    to = big.cls[np.ix_(rows, rows)].ravel()[first]
    y = np.tile(g0, (len(ids), 1))
    y[:, to] = np.asarray(res.X, np.float64)[ids].reshape(len(ids), -1)[:, first]
    y[:, big.fixed_mask] = big.fixed_vals[big.fixed_mask]
    X = y[:, big.cls.ravel()].reshape(len(ids), big.n, big.n)
    Y = np.zeros_like(X)
    Y[np.ix_(np.arange(len(ids)), rows, rows)] = res.dual_matrix[ids]
    return {"X": X, "Z": X.copy(), "Y": Y,
            "rho": np.asarray(res.rho, np.float64)[ids] if keep_rho else np.full(len(ids), rho0)}


class BatchedADMM:
    def __init__(self, ms: MomentStructure, settings: ADMMSettings | None = None,
                 dtype=jnp.float32, device=None, devices=None):
        """devices: list of JAX devices to split the slots over (e.g. jax.devices()).
        Instances are independent, so each device runs ADMM on its own slots with
        no communication. On CPU, create one device per core with
        batchnpa.parallel.devices.configure_cpu_devices() before importing JAX.
        """
        self.ms = ms
        self.settings = st = settings or ADMMSettings()
        self.dtype = jnp.dtype(dtype)
        self.device = device
        self._devices_arg = devices
        self.devices = list(devices) if devices is not None and len(devices) > 1 else None
        self.ndev = len(self.devices) if self.devices else 1
        if self.devices:
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            self._mesh = Mesh(np.array(self.devices), ("b",))
            self._sharding = NamedSharding(self._mesh, P("b"))
        else:
            self._sharding = None
        self._compiled: dict = {}
        self._rescue: BatchedADMM | None = None
        self._pow2_slots = False
        self.fused_active = None  # for "-fused" projections: True if the Pallas kernel is used
        self._extra_compile_s = 0.0
        self._cert_ctx = None  # set by solve() while the certified-bound check is active
        self._cert_best = None  # best bound proven by those checks, per instance of the last solve
        self._masked = False   # set by solve(): masked runs use their own compiled kernels
        if st.mask_average not in ("inside", "all"):
            raise ValueError(f"mask_average must be 'inside' or 'all', got {st.mask_average!r}")
        self.uses_fallback = st.fallback_after is not None
        self.uses_ipm = self.uses_fallback and st.rescue != "eigh"
        self._ipm_pool = None
        self._ipm_workers = 0
        self.limit = min(st.max_iter, st.fallback_after) if self.uses_fallback else st.max_iter

        n, G = ms.n, ms.G
        cls_flat = jnp.asarray(ms.cls.ravel(), dtype=jnp.int32)
        counts = jnp.asarray(ms.counts, dtype=self.dtype)
        fixed_mask = jnp.asarray(ms.fixed_mask)
        fixed_vals = jnp.asarray(ms.fixed_vals, dtype=self.dtype)
        dt = self.dtype
        points = jnp.asarray(adapt_points(st.check_every, st.adapt_growth, st.max_iter))
        limit = self.limit

        def proj_affine(V):
            B = V.shape[0]
            sums = jax.ops.segment_sum(V.reshape(B, n * n).T, cls_flat, num_segments=G).T
            means = jnp.where(fixed_mask, fixed_vals, sums / counts)
            return means[:, cls_flat].reshape(B, n, n)

        def make_proj(kind, poly_dtype):
            if kind == "eigh":
                def proj_psd(V):
                    V = 0.5 * (V + jnp.swapaxes(V, -1, -2))
                    w, Q = jnp.linalg.eigh(V)
                    return (Q * jnp.maximum(w, 0)[:, None, :]) @ jnp.swapaxes(Q, -1, -2)
                return proj_psd
            from .polyproj import make_proj_psd_poly_fused, make_proj_psd_poly_jax
            if kind.endswith("-fused"):  # one fused kernel per matrix if supported here
                base = kind[: -len("-fused")]
                fused = make_proj_psd_poly_fused(base, n, poly_dtype)
                self.fused_active = fused is not None
                return fused if fused is not None else make_proj_psd_poly_jax(
                    base, poly_dtype, st.matmul_precision)
            return make_proj_psd_poly_jax(kind, poly_dtype, st.matmul_precision)

        def fro(M):
            return jnp.sqrt(jnp.sum(M * M, axis=(-2, -1)))

        one = jnp.asarray(1.0, dt)
        alpha = st.relax

        def make_masked(proj_psd):
            """X-step, PSD step and residual norms for masked data (C, m): the cone is
            K_S = {Z : Z_SS PSD}, entries outside S x S are free. With M = m m^T,
            Pi_K(V) = M * Pi_PSD(M * V) + (1 - M) * V; the second mask matters for the
            polynomial projection, whose p(0) need not be 0."""
            inside = st.mask_average == "inside"

            def split(data):
                C, m = data
                M = m[:, :, None] & m[:, None, :]
                B = C.shape[0]
                cnt = jax.ops.segment_sum(M.reshape(B, n * n).astype(dt).T, cls_flat,
                                          num_segments=G).T
                return C, M, jnp.maximum(cnt, 1)

            def affine(V, M, cnt):
                if not inside:
                    return proj_affine(V)
                B = V.shape[0]
                sums = jax.ops.segment_sum(jnp.where(M, V, 0).reshape(B, n * n).T, cls_flat,
                                           num_segments=G).T
                means = jnp.where(fixed_mask, fixed_vals, sums / cnt)
                return jnp.where(M, means[:, cls_flat].reshape(B, n, n), 0)

            def psd(V, M):
                return jnp.where(M, proj_psd(jnp.where(M, V, 0)), 0 if inside else V)

            return split, affine, psd, lambda A, M: fro(jnp.where(M, A, 0))

        def make_chunk(proj_psd):
            m_split, m_affine, m_psd, m_fro = make_masked(proj_psd)

            def chunk(state, data):
                masked = isinstance(data, tuple)
                if masked:
                    C, M, cnt = m_split(data)
                    affine, psd = (lambda V: m_affine(V, M, cnt)), (lambda V: m_psd(V, M))
                    nrm = lambda A: m_fro(A, M)
                else:
                    C, affine, psd, nrm = data, proj_affine, proj_psd, fro

                def body(_, s_):
                    X, Z, U, rho, done, iters, r, s = s_
                    rho3 = rho[:, None, None]
                    Xn = affine(Z - U + C / rho3)
                    Xh = Xn if alpha == 1.0 else alpha * Xn + (1.0 - alpha) * Z
                    Zn = psd(Xh + U)
                    Un = U + Xh - Zn
                    rn = nrm(Xn - Zn) / jnp.maximum(one, jnp.maximum(nrm(Xn), nrm(Zn)))
                    sn = rho * nrm(Zn - Z) / jnp.maximum(one, rho * nrm(Un))
                    keep = done[:, None, None]
                    return (jnp.where(keep, X, Xn), jnp.where(keep, Z, Zn), jnp.where(keep, U, Un),
                            rho, done, iters + (~done).astype(jnp.int32),
                            jnp.where(done, r, rn), jnp.where(done, s, sn))

                X, Z, U, rho, done, iters, r, s = jax.lax.fori_loop(0, st.check_every, body, state)
                bad = ~(jnp.isfinite(r) & jnp.isfinite(s))  # diverged: stop at once
                done = done | ((r <= st.tol) & (s <= st.tol)) | (iters >= limit) | bad
                if st.adaptive_rho:
                    adapt = (~done) & jnp.isin(iters, points)
                    up = adapt & (r > st.mu * s)
                    down = adapt & (s > st.mu * r)
                    f = jnp.where(up, st.tau, jnp.where(down, 1.0 / st.tau, 1.0)).astype(dt)
                    rho = rho * f
                    U = U / f[:, None, None]
                return (X, Z, U, rho, done, iters, r, s)
            return chunk

        def wrap(chunk_fn):
            if self.devices:
                from jax.sharding import PartitionSpec as P
                spec = tuple(P("b") for _ in range(8))  # every state array is slot-leading
                # P("b") is a prefix: it covers C alone and the masked pair (C, m)
                chunk_fn = jax.shard_map(chunk_fn, mesh=self._mesh, in_specs=(spec, P("b")),
                                         out_specs=spec, check_vma=False)
            # No donation: the previous state must stay readable while the next chunk runs
            # (one chunk in flight); costs one extra copy of the state in device memory.
            return jax.jit(chunk_fn)

        rho0 = jnp.asarray(st.rho0, dt)
        inf = jnp.asarray(jnp.inf, dt)

        def refill(state, C, new, empty, Cnew, Xi, Zi, Ui, rhoi, itersi):
            """Slots in `new` get a fresh instance (with initial state Xi.. / itersi);
            slots in `empty` are frozen with no instance."""
            X, Z, U, rho, done, iters, r, s = state
            m3 = new[:, None, None]
            return ((jnp.where(m3, Xi, X), jnp.where(m3, Zi, Z), jnp.where(m3, Ui, U),
                     jnp.where(new, rhoi, rho), jnp.where(new, False, done | empty),
                     jnp.where(new, itersi, iters), jnp.where(new, inf, r), jnp.where(new, inf, s)),
                    jax.tree.map(lambda a, b: jnp.where(new.reshape((-1,) + (1,) * (b.ndim - 1)),
                                                        a, b), Cnew, C))

        want_z = self.uses_fallback or st.repack

        def gather(state, idx):
            """Copy only the selected slots (idx: fixed-size, padded) for the host."""
            X, Z, U, rho, done, iters, r, s = state
            Zg = Z[idx] if want_z else jnp.zeros((idx.shape[0], 1, 1), dt)
            return X[idx], Zg, U[idx], rho[idx], iters[idx], r[idx], s[idx]

        self._gather = jax.jit(gather)
        self._chunk = wrap(make_chunk(make_proj(st.psd_projection, st.poly_dtype)))
        self._refill = jax.jit(refill, donate_argnums=(0, 1))
        self._rho0 = rho0
        # Optional cheap projection for the first warm_iters iterations (applied only
        # before the first refill, while every slot is still in its first iterations).
        self._warm_chunks = (math.ceil(st.warm_iters / st.check_every)
                             if st.warm_projection and st.warm_iters > 0 else 0)
        self._warm = (wrap(make_chunk(make_proj(st.warm_projection, st.warm_poly_dtype)))
                      if self._warm_chunks else None)

    # ------------------------------------------------------------------
    def _put(self, x):
        if self._sharding is not None:
            return jax.device_put(x, self._sharding)
        if self.device is not None:
            return jax.device_put(x, self.device)
        return jnp.asarray(x)

    def padded_size(self, B: int) -> int:
        """Slot count used for a batch of B: min(slots, B), rounded up to a multiple of
        the number of devices."""
        slots = self.settings.slots
        if slots == "auto":
            slots = auto_slots(B, self.ms.n)
        P = B if slots is None else min(slots, B)
        if self._pow2_slots:  # rescue solver: few distinct shapes -> few compilations
            P = 1 << max(0, (P - 1).bit_length())
        return -(-P // self.ndev) * self.ndev

    def _tail_size(self, n_active: int) -> int:
        P = 1 << max(0, (n_active - 1).bit_length())
        P = max(P, self.settings.repack_min_slots)
        return -(-P // self.ndev) * self.ndev

    def _tail_sizes(self, P: int):
        """Slot counts tail re-packing can move to from P (powers of two, >= the minimum)."""
        st = self.settings
        if not st.repack:
            return []
        out, Pt = [], self._tail_size(max(1, int(st.repack_frac * P)))
        while Pt < P and Pt not in out:
            out.append(Pt)
            if Pt <= st.repack_min_slots:
                break
            Pt = self._tail_size(max(1, int(st.repack_frac * Pt)))
        return out

    @staticmethod
    def _buckets(P: int):
        """Gather sizes: powers of two below P, and P itself."""
        out, b = [], 1
        while b < P:
            out.append(b)
            b *= 2
        return out + [P]

    def warmup(self, B: int) -> float:
        """Run every compiled kernel for batch B once on dummy data (one 50-iteration
        chunk, a refill, a gather) so first-call costs (GPU autotuning, allocation,
        first transfers) stay out of timed solves. Same batch size, same kernels.
        Returns seconds."""
        t0 = time.perf_counter()
        self.compile(B)
        P = self.padded_size(B)
        K = self._compiled[P, self._masked]
        n, dt = self.ms.n, self.dtype
        state = self._zero_state(P)
        Cd = self._zero_data(P)
        mask = self._put(np.zeros(P, bool))
        z = self._zero_data(P)
        state, Cd = K["refill"](state, Cd, mask, mask, z, self._put(np.zeros((P, n, n), dt)),
                                self._put(np.zeros((P, n, n), dt)), self._put(np.zeros((P, n, n), dt)),
                                self._put(np.full(P, self.settings.rho0, dt)), self._put(np.zeros(P, np.int32)))
        state = K["chunk"](state, Cd)
        if "warm" in K:
            state = K["warm"](state, Cd)
        for b, g in K["gather"].items():
            jax.block_until_ready(g(state, self._put_replicated(np.zeros(b, np.int32))))
        jax.block_until_ready(state)
        for Pt in self._tail_sizes(P):  # smaller slot counts used by tail re-packing
            self._compile_P(Pt)
        if self.uses_ipm:  # start the interior-point worker processes now, not in a timed solve
            self.start_rescue_pool()
        elif self.uses_fallback:  # warm the eigh rescue solver for the likely small batch sizes
            rescue = self._rescue_solver()
            b = 1
            while b <= min(64, B):
                rescue.warmup(b)
                b *= 2
        return time.perf_counter() - t0

    def cost(self, B: int):
        """XLA cost analysis of the chunk kernel for batch B: {'flops', 'bytes'} or None.
        XLA counts a loop body once, so these are per ADMM iteration over all P slots.
        Custom calls (e.g. cuSOLVER eigh) may count as zero FLOPs."""
        self.compile(B)
        return self._compiled[self.padded_size(B), self._masked].get("cost")

    def _zero_state(self, P: int):
        n, dt = self.ms.n, self.dtype
        # Separate buffers: the state is donated, and a buffer cannot be donated twice.
        return tuple(self._put(a) for a in (
            np.zeros((P, n, n), dt), np.zeros((P, n, n), dt), np.zeros((P, n, n), dt),
            np.full((P,), self.settings.rho0, dt), np.ones((P,), bool), np.zeros((P,), np.int32),
            np.full((P,), np.inf, dt), np.full((P,), np.inf, dt)))

    def _zero_data(self, P: int):
        """Per-slot problem data: C, or (C, row mask) for a masked run."""
        n = self.ms.n
        C = self._put(np.zeros((P, n, n), self.dtype))
        return (C, self._put(np.zeros((P, n), bool))) if self._masked else C

    def compile(self, B: int) -> float:
        """Ahead-of-time compile the kernels for a batch of B; returns compile seconds."""
        return self._compile_P(self.padded_size(B))

    def _compile_P(self, P: int) -> float:
        if (P, self._masked) in self._compiled:
            return 0.0
        t0 = time.perf_counter()
        n, dt = self.ms.n, self.dtype
        sds = lambda shape, d: jax.ShapeDtypeStruct(shape, d, sharding=self._sharding)
        state = tuple(sds(a.shape, a.dtype) for a in self._zero_state(P))
        A = sds((P, n, n), dt)
        C = (A, sds((P, n), jnp.bool_)) if self._masked else A
        mask = sds((P,), jnp.bool_)
        kernels = {"chunk": self._chunk.lower(state, C).compile(),
                   "refill": self._refill.lower(state, C, mask, mask, C, A, A, A,
                                                sds((P,), dt), sds((P,), jnp.int32)).compile()}
        if self._warm is not None:
            kernels["warm"] = self._warm.lower(state, C).compile()
        kernels["gather"] = {b: self._gather.lower(state, jax.ShapeDtypeStruct((b,), jnp.int32)).compile()
                             for b in self._buckets(P)}
        try:  # XLA's own count of FLOPs / bytes for one chunk (check_every iterations, P slots)
            ca = kernels["chunk"].cost_analysis()
            ca = ca[0] if isinstance(ca, (list, tuple)) else ca
            kernels["cost"] = {"flops": float(ca.get("flops", 0.0)),
                               "bytes": float(ca.get("bytes accessed", 0.0))}
        except Exception:
            kernels["cost"] = None
        self._compiled[P, self._masked] = kernels
        return time.perf_counter() - t0

    # ------------------------------------------------------------------
    def _run(self, Cs: np.ndarray, init: dict | None = None, on_harvest=None,
             P: int | None = None, gids: np.ndarray | None = None,
             mask: np.ndarray | None = None) -> dict:
        """Solve scaled objectives Cs (N, n, n) with compaction; return per-instance arrays.

        One chunk is always in flight: chunk k+1 is dispatched before the host reads
        chunk k's done flags, so host decisions overlap device work. Decisions are one
        chunk late, which is safe because finished slots are frozen. Only finished
        slots are copied to the host. on_harvest(ids, out) is called for each set of
        harvested instances (used to overlap certification with solving).
        gids: global instance ids of Cs (for the certified-bound check).
        mask: (N, n) row masks (masked runs); a mask travels with its instance.
        """
        st, n, dt = self.settings, self.ms.n, self.dtype
        N = Cs.shape[0]
        P = P or self.padded_size(N)
        self._extra_compile_s += self._compile_P(P)  # no-op if precompiled (warmup)
        K = self._compiled[P, self._masked]
        want_z = self.uses_fallback or st.repack
        out = {"X": np.empty((N, n, n), dt), "Z": np.empty((N, n, n), dt) if want_z else None,
               "U": np.empty((N, n, n), dt), "rho": np.empty(N, dt), "iters": np.empty(N, np.int64),
               "r": np.empty(N, dt), "s": np.empty(N, dt)}
        slot = np.full(P, -1)
        buckets = sorted(K["gather"])
        # stall detection (polynomial projections with fallback): per slot, the reference
        # residual and the iteration count at which it was last halved
        stall = self.uses_fallback
        ref = np.full(P, np.inf)
        ref_it = np.zeros(P, np.int64)
        out["evicted"] = np.zeros(N, bool)
        out["cert_stopped"] = np.zeros(N, bool)
        gids = np.arange(N) if gids is None else gids
        cx = self._cert_ctx
        cert_chunks = max(1, (st.cert_every or 1) // st.check_every)
        cstop = np.zeros(P, bool)   # per slot: stopped by the certified-bound check
        cfut, last_cert = None, 0
        out["pending"] = np.zeros(0, int)   # instances moved to a smaller batch (tail re-packing)
        repack_at = int(st.repack_frac * P) if (st.repack and P > st.repack_min_slots) else -1

        def inits(ids):
            k = len(ids)
            if init is None:
                return (np.zeros((k, n, n), dt), np.zeros((k, n, n), dt), np.zeros((k, n, n), dt),
                        np.full(k, st.rho0, dt), np.zeros(k, np.int32))
            return (init["X"][ids].astype(dt), init["Z"][ids].astype(dt), init["U"][ids].astype(dt),
                    init["rho"][ids].astype(dt), init["iters"][ids].astype(np.int32))

        def fill(state, Cd, new_slots, ids, empty):
            new = np.zeros(P, bool)
            new[new_slots] = True
            arrs = [np.zeros((P, n, n), dt) for _ in range(4)] + [np.full(P, st.rho0, dt),
                                                                  np.zeros(P, np.int32)]
            arrs[0][new_slots] = Cs[ids]
            for a, v in zip(arrs[1:], inits(ids)):
                a[new_slots] = v
            data = self._put(arrs[0])
            if self._masked:
                m = np.zeros((P, n), bool)
                m[new_slots] = mask[ids]
                data = (data, self._put(m))
            return K["refill"](state, Cd, self._put(new), self._put(empty), data,
                               *(self._put(a) for a in arrs[1:]))

        def harvest(state, which):
            sl = np.flatnonzero(which)
            if sl.size == 0:
                return
            b = next(x for x in buckets if x >= sl.size)
            idx = np.zeros(b, np.int32)
            idx[: sl.size] = sl
            g = [np.asarray(a)[: sl.size] for a in K["gather"][b](state, self._put_replicated(idx))]
            ids = slot[sl]
            for key, a in zip(("X", "Z", "U", "rho", "iters", "r", "s"), g):
                if out[key] is not None:
                    out[key][ids] = a
            if self.uses_fallback:  # diverged instances are restarted by the eigh rescue
                bad = ~(np.isfinite(out["r"][ids]) & np.isfinite(out["s"][ids]))
                out["evicted"][ids[bad]] = True
            if on_harvest is not None:
                on_harvest(ids, out)

        state = self._zero_state(P)
        Cd = self._zero_data(P)
        first = np.arange(min(P, N))
        state, Cd = fill(state, Cd, first, first, np.zeros(P, bool))
        slot[first] = first
        next_i = len(first)

        def step(state, chunks):
            use_warm = ("warm" in K and refills == 0 and init is None and chunks < self._warm_chunks)
            return (K["warm"] if use_warm else K["chunk"])(state, Cd)

        refills, chunks = 0, 0
        min_free = max(1, math.ceil(st.refill_frac * P))
        cap = (st.max_iter // st.check_every + 2) * (math.ceil(N / P) + 1) * 4
        prev = state
        state = step(state, chunks)          # chunk 1 in flight
        chunks += 1
        while chunks < cap:
            nxt = step(state, chunks)        # dispatch chunk k+1 (async) ...
            chunks += 1
            done = np.asarray(state[4])      # ... while reading chunk k's flags
            occ = slot >= 0
            if cx is not None:
                if cfut is not None:
                    # applied exactly one chunk after submission (waiting if needed), so
                    # results do not depend on thread timing (reproducible, resumable)
                    hit_mask, sl_c, lid_c = cfut[0].result(), cfut[1], cfut[2]
                    hit = sl_c[hit_mask & (slot[sl_c] == lid_c)]  # instance still in its slot
                    cstop[hit] = True
                    out["cert_stopped"][slot[hit]] = True
                    cfut = None
                done = done | cstop
                if cfut is None and chunks - last_cert >= cert_chunks:
                    sl_c = np.flatnonzero(occ & ~done)
                    if sl_c.size:
                        b = next(x for x in buckets if x >= sl_c.size)
                        idx = np.zeros(b, np.int32)
                        idx[: sl_c.size] = sl_c
                        Xg, _, Ug, rhog, _, rg, _ = (np.asarray(a)[: sl_c.size] for a in
                                                     K["gather"][b](state, self._put_replicated(idx)))
                        cfut = (cx["pool"].submit(cx["check"], gids[slot[sl_c]], Xg, Ug, rhog, rg),
                                sl_c, slot[sl_c].copy())
                    last_cert = chunks
            if stall:
                it_k = np.asarray(state[5]).astype(np.int64)
                rs = np.maximum(np.asarray(state[6]), np.asarray(state[7])).astype(np.float64)
                better = rs <= st.stall_factor * ref
                ref = np.where(better, rs, ref)
                ref_it = np.where(better, it_k, ref_it)
                stalled = (occ & ~done & (it_k >= st.stall_min_iters)
                           & (it_k - ref_it >= st.stall_window))
                if stalled.any():
                    out["evicted"][slot[stalled]] = True
                    done = done | stalled    # leave the slot now; finished later by eigh
            fin = occ & done
            queue = N - next_i
            if not (occ & ~done).any() and queue == 0:
                harvest(nxt, fin)            # frozen slots are identical in chunk k+1
                state = nxt
                break
            active = occ & ~done
            if queue == 0 and 0 < active.sum() <= repack_at and self._tail_size(int(active.sum())) < P:
                # tail re-packing: finish the last few instances in a smaller batch
                harvest(nxt, fin)
                pend_slots = np.flatnonzero(active)
                b = next(x for x in buckets if x >= pend_slots.size)
                idx = np.zeros(b, np.int32)
                idx[: pend_slots.size] = pend_slots
                g = [np.asarray(a)[: pend_slots.size]
                     for a in K["gather"][b](nxt, self._put_replicated(idx))]
                ids = slot[pend_slots]
                for key, a in zip(("X", "Z", "U", "rho", "iters", "r", "s"), g):
                    if out[key] is not None:
                        out[key][ids] = a
                out["pending"] = ids
                state = nxt
                break
            if queue > 0 and (fin.sum() >= min_free or not (occ & ~done).any()):
                harvest(nxt, fin)
                free = np.flatnonzero(fin)
                take = free[:queue]
                ids = np.arange(next_i, next_i + len(take))
                empty = fin.copy()
                empty[take] = False
                slot[free] = -1
                nxt, Cd = fill(nxt, Cd, take, ids, empty)
                slot[take] = ids
                ref[free], ref_it[free] = np.inf, 0
                cstop[free] = False
                next_i += len(take)
                refills += 1
            elif (stall or cx is not None) and queue == 0 and (fin & ~np.asarray(state[4])).any():
                # stalled / certified-stopped slots with an empty queue: harvest and freeze
                # them now (with work still queued they wait for the next refill)
                which = fin & ~np.asarray(state[4])
                harvest(nxt, which)
                slot[which] = -1
                cstop[which] = False
                nxt, Cd = fill(nxt, Cd, np.array([], int), np.array([], int), which)
            prev, state = state, nxt
        del prev
        jax.block_until_ready(state)
        out["refills"], out["chunks"], out["slots"] = refills, chunks, P
        return out

    def _run_repacking(self, Cs, init, on_harvest, gids=None, mask=None):
        """_run, then keep finishing re-packed tail instances in smaller batches."""
        gids = np.arange(Cs.shape[0]) if gids is None else gids
        out = self._run(Cs, init, on_harvest, gids=gids, mask=mask)
        out["repacks"] = 0
        pend = out["pending"]
        keys = ("X", "Z", "U", "rho", "iters", "r", "s")
        while pend.size:
            sub_init = {k: out[k][pend] for k in ("X", "Z", "U", "rho", "iters")}

            def hook(ids, o, pend=pend):
                g = pend[ids]
                for k in keys:
                    if out[k] is not None and o[k] is not None:
                        out[k][g] = o[k][ids]
                out["evicted"][g] = o["evicted"][ids]
                out["cert_stopped"][g] = o["cert_stopped"][ids]
                if on_harvest is not None:
                    on_harvest(g, out)

            sub = self._run(Cs[pend], sub_init, hook, P=self._tail_size(pend.size), gids=gids[pend],
                            mask=None if mask is None else mask[pend])
            out["repacks"] += 1
            out["chunks"] += sub["chunks"]
            pend = pend[sub["pending"]]
        return out

    def _put_replicated(self, x):
        if self._sharding is not None:
            from jax.sharding import NamedSharding, PartitionSpec as P
            return jax.device_put(x, NamedSharding(self._mesh, P()))
        return self._put(x)

    def solve(self, C, offset=None, on_final=None, target=None, mask=None, init=None) -> ADMMResult:
        """Solve a batch. on_final(ids, Y, C_ids, offset_ids), if given, is called as soon
        as instances are final (converged, or out of iterations with no fallback left),
        with their FP64 dual matrices Y = scale * rho * U; see solve_certify.

        target: optional (B,) array; with settings.cert_every, an instance stops as soon
        as its certified bound is <= target (e.g. the census threshold L + delta).

        mask: optional (B, n) bool array: instance i solves the relaxation restricted to
        the rows S_i = {j : mask[i, j]} (builder.masks), all in this template. None keeps
        the unmasked kernels. With mask_average="inside" (default) X, Z and U are zero
        outside S x S; certify with certify_batch(..., mask=mask).

        init: optional start state {"X", "Z", "Y", "rho"} (B leading): matrices and the
        *unscaled* dual matrix, e.g. from lift_state after a lower level. Iteration counts
        start at 0, so the rho schedule restarts."""
        st = self.settings
        C_np = np.asarray(C, dtype=np.float64)
        B = C_np.shape[0]
        C_cert = C_np                 # the certificate always uses the given matrices
        self._cert_best = None
        self._masked = mask is not None
        if self._masked:
            from ..builder.masks import restrict_objective
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (B, self.ms.n):
                raise ValueError(f"mask must have shape {(B, self.ms.n)}, got {mask.shape}")
            if self.uses_ipm:
                raise ValueError("masked batches need rescue='eigh' (or fallback_after=None)")
            if st.mask_average == "inside":
                C_np = restrict_objective(self.ms, C_np, mask)
        offset = np.zeros(B) if offset is None else np.asarray(offset, dtype=np.float64)
        scale = objective_scale(C_np, st.scale_objective)
        Cs = (C_np / scale[:, None, None]).astype(self.dtype)
        compile_time = self.compile(B)
        if init is not None:          # U = Y / (rho * scale) in this instance's scaling
            rho = np.asarray(init["rho"], dtype=np.float64)
            init = {"X": np.asarray(init["X"]), "Z": np.asarray(init["Z"]),
                    "U": np.asarray(init["Y"], np.float64) / (rho * scale)[:, None, None],
                    "rho": rho, "iters": np.zeros(B, np.int32)}

        def emit(ids_global, out, local_ids):
            if on_final is None or len(ids_global) == 0:
                return
            Y = ((scale[ids_global] * out["rho"][local_ids].astype(np.float64))[:, None, None]
                 * out["U"][local_ids].astype(np.float64))
            on_final(ids_global, Y, C_cert[ids_global], offset[ids_global])

        def needs_rescue(out, ids):
            conv = (out["r"][ids] <= st.tol) & (out["s"][ids] <= st.tol)
            return self.uses_fallback & ~conv & ~out["cert_stopped"][ids] & (out["evicted"][ids] | (
                (out["iters"][ids] >= self.limit) & (self.limit < st.max_iter)))

        ipm_jobs, submitted = [], np.zeros(B, bool)
        if self.uses_ipm:
            compile_time += self.start_rescue_pool()   # no-op once started (e.g. by warmup)

        def submit_ipm(ids):
            """Send evicted instances to the interior-point workers right away."""
            from .reference import _pool_solve
            ids = ids[~submitted[ids]]
            submitted[ids] = True
            for s0 in range(0, ids.size, 2):
                part = ids[s0:s0 + 2]
                ipm_jobs.append(self._ipm_pool.submit(
                    _pool_solve, [(int(i), C_np[i], float(offset[i])) for i in part]))

        def hook_main(ids, out):
            resc = needs_rescue(out, ids)
            if self.uses_ipm and resc.any():
                submit_ipm(ids[resc])
            if on_final is not None:
                emit(ids[~resc], out, ids[~resc])

        pool = None
        if st.cert_every and (target is not None or st.cert_gap is not None):
            import os
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1))
            tgt = None if target is None else np.asarray(target, dtype=np.float64)
            self._cert_best = np.full(B, np.inf)
            self._cert_ctx = {"pool": pool, "check": self._make_cert_check(
                C_np, C_cert, offset, scale, tgt, mask, self._cert_best)}
        t0 = time.perf_counter()
        self._extra_compile_s = 0.0
        try:
            out = self._run_repacking(Cs, init, hook_main, mask=mask)
            conv = (out["r"] <= st.tol) & (out["s"] <= st.tol)
            evicted = np.zeros(B, bool)
            rescue_s, rescue_failed = 0.0, 0
            if self.uses_fallback:
                evicted = needs_rescue(out, np.arange(B))
                if evicted.any() and self.uses_ipm:
                    submit_ipm(np.flatnonzero(evicted))      # any not yet submitted
                    t1 = time.perf_counter()
                    rows = [r for f in ipm_jobs for r in f.result()]
                    rescue_s = time.perf_counter() - t1      # wait after the batch finished
                    good = [r for r in rows if r[6] is not None and np.isfinite(r[6]).all()
                            and r[5] is not None]
                    bad = np.array(sorted({r[0] for r in rows} - {r[0] for r in good}), int)
                    rescue_failed = bad.size
                    if good:
                        gi = np.array([r[0] for r in good])
                        Xg = np.stack([r[5] for r in good])
                        Yg = np.stack([r[6] for r in good])
                        out["X"][gi] = Xg
                        if out["Z"] is not None:
                            out["Z"][gi] = Xg
                        out["rho"][gi] = 1.0
                        out["U"][gi] = Yg / scale[gi, None, None]   # dual_matrix == Yg
                        out["r"][gi] = 0.0
                        out["s"][gi] = 0.0
                        if on_final is not None:
                            on_final(gi, Yg, C_np[gi], offset[gi])
                    if bad.size:     # solver failed: keep the ADMM state; its bound is valid
                        emit(bad, out, bad)
                    conv = (out["r"] <= st.tol) & (out["s"] <= st.tol)
                elif evicted.any():
                    ev = np.flatnonzero(evicted)
                    init = {k: out[k][ev].copy() for k in ("X", "Z", "U", "rho", "iters")}
                    # diverged instances restart from scratch (their state is garbage)
                    bad = ~(np.isfinite(out["r"][ev]) & np.isfinite(out["s"][ev])
                            & np.isfinite(init["U"]).all(axis=(1, 2)))
                    for k in ("X", "Z", "U"):
                        init[k][bad] = 0
                    init["rho"][bad] = st.rho0
                    init["iters"][bad] = 0
                    rescue = self._rescue_solver()
                    rescue._cert_ctx = self._cert_ctx
                    rescue._masked = self._masked
                    c_s = rescue.compile(len(ev))
                    compile_time += c_s
                    t0 += c_s  # keep compilation out of the solve time
                    t1 = time.perf_counter()
                    rescue._extra_compile_s = 0.0
                    sub = rescue._run_repacking(Cs[ev], init, lambda ids, o: emit(ev[ids], o, ids),
                                                gids=ev, mask=None if mask is None else mask[ev])
                    compile_time += rescue._extra_compile_s
                    t0 += rescue._extra_compile_s
                    rescue_s = time.perf_counter() - t1
                    for k in ("X", "U", "rho", "iters", "r", "s", "cert_stopped"):
                        out[k][ev] = sub[k]
                    conv = (out["r"] <= st.tol) & (out["s"] <= st.tol)
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
                self._cert_ctx = None
                if self._rescue is not None:
                    self._rescue._cert_ctx = None
        compile_time += self._extra_compile_s
        solve_time = time.perf_counter() - t0 - self._extra_compile_s
        nonfinite = ~(np.isfinite(out["r"]) & np.isfinite(out["s"]))

        X = out["X"]
        primal = np.einsum("bij,bij->b", C_np, X.astype(np.float64)) + offset
        return ADMMResult(X=X, Z=out["Z"] if out["Z"] is not None else X, U=out["U"], rho=out["rho"],
                          iters=out["iters"], converged=conv, r_rel=out["r"], s_rel=out["s"],
                          primal_value=primal, scale=scale, solve_time=solve_time,
                          compile_time=compile_time, stopped_early=out["cert_stopped"] & ~conv,
                          meta={"backend": "jax", "dtype": self.dtype.name,
                                "psd_projection": st.psd_projection, "poly_dtype": st.poly_dtype,
                                "matmul_precision": st.matmul_precision,
                                "warm": [st.warm_projection, st.warm_poly_dtype, st.warm_iters]
                                if self._warm_chunks else None,
                                "fused_active": self.fused_active,
                                "slots": out["slots"], "refills": out["refills"],
                                "repacks": out.get("repacks", 0),
                                "chunks": out["chunks"],
                                "fallback_after": self.limit if self.uses_fallback else None,
                                "rescue": st.rescue if self.uses_fallback else None,
                                "evicted": int(evicted.sum()), "rescue_s": rescue_s,
                                "rescue_failed": rescue_failed,
                                "cert_stopped": int((out["cert_stopped"] & ~conv).sum()),
                                "nonfinite": int(nonfinite.sum()),
                                "device": str(jax.devices()[0] if self.device is None else self.device),
                                "n_devices": self.ndev})

    def _make_cert_check(self, C_np, C_cert, offset, scale, target, mask, best):
        """Host-side check for the certified-bound early stop: given global ids and the
        gathered (X, U, rho, r) of active slots, return a bool mask of instances to stop.

        Every bound computed here is proven, so the smallest one is kept in ``best``. The
        final state of a stopped instance is up to two chunks later, and its own bound can
        have drifted back above the target; without ``best`` that proof would be lost."""
        from ..certify.bounds import _certify_chunk
        st = self.settings

        def check(g, X, U, rho, r):
            Y = (scale[g] * rho.astype(np.float64))[:, None, None] * U.astype(np.float64)
            bound = _certify_chunk(self.ms, C_cert[g], offset[g], Y,
                                   None if mask is None else mask[g])["bound"]
            best[g] = np.fmin(best[g], bound)
            stop = np.zeros(len(g), bool)
            if target is not None:
                stop |= bound <= target[g]
            if st.cert_gap is not None:
                primal = np.einsum("bij,bij->b", C_np[g], X.astype(np.float64)) + offset[g]
                stop |= (bound - primal <= st.cert_gap) & (r <= st.cert_max_r)
            return stop & np.isfinite(bound)
        return check

    def solve_certify(self, C, offset=None, workers: int | None = None, target=None, mask=None,
                      init=None):
        """Solve and certify with overlap: final instances are certified on CPU threads
        while the device keeps solving the rest (pipelining).

        Returns (ADMMResult, cert dict as from certify_batch, timing dict). timing:
        total_s (wall clock), tail_s (time spent waiting for certification after the
        solve finished, i.e. the part not hidden behind device work).
        """
        import os
        from concurrent.futures import ThreadPoolExecutor
        from ..certify.bounds import _certify_chunk

        B = np.asarray(C).shape[0]
        mask = None if mask is None else np.asarray(mask, dtype=bool)
        keys = ("bound", "dual_value", "lam_max", "eq_residual", "correction", "ok")
        cert = {k: np.full(B, np.nan) for k in keys}
        cert["ok"] = np.zeros(B, bool)
        pool = ThreadPoolExecutor(max_workers=workers or (os.cpu_count() or 1))
        futures = []

        def job(ids, Y, Cb, offb):
            r = _certify_chunk(self.ms, Cb, offb, Y, None if mask is None else mask[ids])
            for k in keys:
                cert[k][ids] = r[k]

        t0 = time.perf_counter()
        res = self.solve(C, offset, on_final=lambda *a: futures.append(pool.submit(job, *a)),
                         target=target, mask=mask, init=init)
        t1 = time.perf_counter()
        for f in futures:
            f.result()
        pool.shutdown()
        if self._cert_best is not None:          # proven by an early-stop check
            cert["bound"] = np.minimum(cert["bound"], self._cert_best)
            cert["correction"] = cert["bound"] - cert["dual_value"]
        t2 = time.perf_counter()
        return res, cert, {"total_s": t2 - t0, "tail_s": t2 - t1, "jobs": len(futures)}

    def start_rescue_pool(self) -> float:
        """Start the interior-point rescue workers (settings.rescue != "eigh") if not yet
        running. Returns the start-up seconds (0 if already running)."""
        if not self.uses_ipm or self._ipm_pool is not None:
            return 0.0
        import os
        from .reference import process_pool
        st = self.settings
        w = st.rescue_workers or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                                  else (os.cpu_count() or 1))
        self._ipm_pool, startup, _ = process_pool(self.ms, w, st.rescue, st.rescue_tol)
        self._ipm_workers = w
        return startup

    def close(self):
        """Shut down the interior-point rescue workers, if any."""
        if self._ipm_pool is not None:
            self._ipm_pool.shutdown(cancel_futures=True)
            self._ipm_pool = None

    def _rescue_solver(self) -> "BatchedADMM":
        if self._rescue is None:
            st = dataclasses.replace(self.settings, psd_projection="eigh", poly_dtype=None,
                                     warm_projection=None, warm_iters=0, fallback_after=None)
            self._rescue = BatchedADMM(self.ms, st, dtype=self.dtype, device=self.device,
                                       devices=self._devices_arg)
            self._rescue._pow2_slots = True
        return self._rescue
