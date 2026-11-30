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

Polynomial projections can stall on rare instances (eigenvalues inside the
filter's flat band). With ``fallback_after``, an instance not converged after
that many iterations is frozen and later finished by an ``eigh`` solver,
which continues from its current (X, Z, U, rho, iteration count).

The structure is baked into the kernels as constants, so one ``BatchedADMM``
is built per scenario/level and reused. Kernels are compiled ahead of time per
slot count, and compilation is timed separately.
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
from .common import ADMMResult, ADMMSettings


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
        self.uses_fallback = st.psd_projection != "eigh" and st.fallback_after is not None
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
            from .polyproj import make_proj_psd_poly_jax
            return make_proj_psd_poly_jax(kind, poly_dtype, st.matmul_precision)

        def fro(M):
            return jnp.sqrt(jnp.sum(M * M, axis=(-2, -1)))

        one = jnp.asarray(1.0, dt)
        alpha = st.relax

        def make_chunk(proj_psd):
            def chunk(state, C):
                def body(_, s_):
                    X, Z, U, rho, done, iters, r, s = s_
                    rho3 = rho[:, None, None]
                    Xn = proj_affine(Z - U + C / rho3)
                    Xh = Xn if alpha == 1.0 else alpha * Xn + (1.0 - alpha) * Z
                    Zn = proj_psd(Xh + U)
                    Un = U + Xh - Zn
                    rn = fro(Xn - Zn) / jnp.maximum(one, jnp.maximum(fro(Xn), fro(Zn)))
                    sn = rho * fro(Zn - Z) / jnp.maximum(one, rho * fro(Un))
                    keep = done[:, None, None]
                    return (jnp.where(keep, X, Xn), jnp.where(keep, Z, Zn), jnp.where(keep, U, Un),
                            rho, done, iters + (~done).astype(jnp.int32),
                            jnp.where(done, r, rn), jnp.where(done, s, sn))

                X, Z, U, rho, done, iters, r, s = jax.lax.fori_loop(0, st.check_every, body, state)
                done = done | ((r <= st.tol) & (s <= st.tol)) | (iters >= limit)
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
                chunk_fn = jax.shard_map(chunk_fn, mesh=self._mesh, in_specs=(spec, P("b")),
                                         out_specs=spec, check_vma=False)
            return jax.jit(chunk_fn, donate_argnums=(0,))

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
                    jnp.where(m3, Cnew, C))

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
        P = B if self.settings.slots is None else min(self.settings.slots, B)
        return -(-P // self.ndev) * self.ndev

    def _zero_state(self, P: int):
        n, dt = self.ms.n, self.dtype
        # Separate buffers: the state is donated, and a buffer cannot be donated twice.
        return tuple(self._put(a) for a in (
            np.zeros((P, n, n), dt), np.zeros((P, n, n), dt), np.zeros((P, n, n), dt),
            np.full((P,), self.settings.rho0, dt), np.ones((P,), bool), np.zeros((P,), np.int32),
            np.full((P,), np.inf, dt), np.full((P,), np.inf, dt)))

    def compile(self, B: int) -> float:
        """Ahead-of-time compile the kernels for a batch of B; returns compile seconds."""
        P = self.padded_size(B)
        if P in self._compiled:
            return 0.0
        t0 = time.perf_counter()
        n, dt = self.ms.n, self.dtype
        sds = lambda shape, d: jax.ShapeDtypeStruct(shape, d, sharding=self._sharding)
        state = tuple(sds(a.shape, a.dtype) for a in self._zero_state(P))
        C = sds((P, n, n), dt)
        mask = sds((P,), jnp.bool_)
        kernels = {"chunk": self._chunk.lower(state, C).compile(),
                   "refill": self._refill.lower(state, C, mask, mask, C, C, C, C,
                                                sds((P,), dt), sds((P,), jnp.int32)).compile()}
        if self._warm is not None:
            kernels["warm"] = self._warm.lower(state, C).compile()
        self._compiled[P] = kernels
        return time.perf_counter() - t0

    # ------------------------------------------------------------------
    def _run(self, Cs: np.ndarray, init: dict | None = None) -> dict:
        """Solve scaled objectives Cs (N, n, n) with compaction; return per-instance arrays."""
        st, n, dt = self.settings, self.ms.n, self.dtype
        N = Cs.shape[0]
        P = self.padded_size(N)
        K = self._compiled[P]
        out = {"X": np.empty((N, n, n), dt), "Z": np.empty((N, n, n), dt), "U": np.empty((N, n, n), dt),
               "rho": np.empty(N, dt), "iters": np.empty(N, np.int64),
               "r": np.empty(N, dt), "s": np.empty(N, dt)}
        slot = np.full(P, -1)
        next_i = 0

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
            return K["refill"](state, Cd, self._put(new), self._put(empty),
                               *(self._put(a) for a in arrs))

        def harvest(state, which):
            host = [np.asarray(state[i]) for i in (0, 1, 2, 3, 5, 6, 7)]
            ids = slot[which]
            for key, a in zip(("X", "Z", "U", "rho", "iters", "r", "s"), host):
                out[key][ids] = a[which]

        state = self._zero_state(P)
        Cd = self._put(np.zeros((P, n, n), dt))
        first = np.arange(min(P, N))
        state, Cd = fill(state, Cd, first, first, np.zeros(P, bool))
        slot[first] = first
        next_i = len(first)

        refills, chunks = 0, 0
        min_free = max(1, math.ceil(st.refill_frac * P))
        cap = (st.max_iter // st.check_every + 2) * (math.ceil(N / P) + 1) * 4
        while chunks < cap:
            use_warm = "warm" in K and refills == 0 and init is None and chunks < self._warm_chunks
            state = (K["warm"] if use_warm else K["chunk"])(state, Cd)
            chunks += 1
            done = np.asarray(state[4])
            occ = slot >= 0
            fin = occ & done
            queue = N - next_i
            if not (occ & ~done).any() and queue == 0:
                harvest(state, fin)
                break
            if queue > 0 and (fin.sum() >= min_free or not (occ & ~done).any()):
                harvest(state, fin)
                free = np.flatnonzero(fin)
                take = free[:queue]
                ids = np.arange(next_i, next_i + len(take))
                empty = fin.copy()
                empty[take] = False
                slot[free] = -1
                state, Cd = fill(state, Cd, take, ids, empty)
                slot[take] = ids
                next_i += len(take)
                refills += 1
        jax.block_until_ready(state)
        out["refills"], out["chunks"], out["slots"] = refills, chunks, P
        return out

    def solve(self, C, offset=None) -> ADMMResult:
        st = self.settings
        C_np = np.asarray(C, dtype=np.float64)
        B = C_np.shape[0]
        offset = np.zeros(B) if offset is None else np.asarray(offset, dtype=np.float64)
        scale = objective_scale(C_np, st.scale_objective)
        Cs = (C_np / scale[:, None, None]).astype(self.dtype)
        compile_time = self.compile(B)

        t0 = time.perf_counter()
        out = self._run(Cs)
        conv = (out["r"] <= st.tol) & (out["s"] <= st.tol)
        evicted = np.zeros(B, bool)
        rescue_s = 0.0
        if self.uses_fallback:
            evicted = ~conv & (out["iters"] >= self.limit) & (self.limit < st.max_iter)
            if evicted.any():
                ev = np.flatnonzero(evicted)
                rescue = self._rescue_solver()
                compile_time += rescue.compile(len(ev))
                t1 = time.perf_counter()
                sub = rescue._run(Cs[ev], init={k: out[k][ev] for k in ("X", "Z", "U", "rho", "iters")})
                rescue_s = time.perf_counter() - t1
                for k in ("X", "Z", "U", "rho", "iters", "r", "s"):
                    out[k][ev] = sub[k]
                conv = (out["r"] <= st.tol) & (out["s"] <= st.tol)
        solve_time = time.perf_counter() - t0

        X = out["X"]
        primal = np.einsum("bij,bij->b", C_np, X.astype(np.float64)) + offset
        return ADMMResult(X=X, Z=out["Z"], U=out["U"], rho=out["rho"], iters=out["iters"],
                          converged=conv, r_rel=out["r"], s_rel=out["s"],
                          primal_value=primal, scale=scale, solve_time=solve_time,
                          compile_time=compile_time,
                          meta={"backend": "jax", "dtype": self.dtype.name,
                                "psd_projection": st.psd_projection, "poly_dtype": st.poly_dtype,
                                "matmul_precision": st.matmul_precision,
                                "warm": [st.warm_projection, st.warm_poly_dtype, st.warm_iters]
                                if self._warm_chunks else None,
                                "slots": out["slots"], "refills": out["refills"],
                                "chunks": out["chunks"],
                                "fallback_after": self.limit if self.uses_fallback else None,
                                "evicted": int(evicted.sum()), "rescue_s": rescue_s,
                                "device": str(jax.devices()[0] if self.device is None else self.device),
                                "n_devices": self.ndev})

    def _rescue_solver(self) -> "BatchedADMM":
        if self._rescue is None:
            st = dataclasses.replace(self.settings, psd_projection="eigh", poly_dtype=None,
                                     warm_projection=None, warm_iters=0, fallback_after=None)
            self._rescue = BatchedADMM(self.ms, st, dtype=self.dtype, device=self.device,
                                       devices=self._devices_arg)
        return self._rescue
