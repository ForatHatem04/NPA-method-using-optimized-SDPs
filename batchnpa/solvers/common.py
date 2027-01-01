"""Types and settings shared by all ADMM backends.

All backends solve, for every instance b of the batch,

    maximize <C_b, X> + offset_b   s.t.  X in A (shared affine set),  X PSD

with scaled ADMM on the splitting X = Z:

    X <- Pi_A(Z - U + C / rho)
    Z <- Pi_PSD(X + U)
    U <- U + X - Z

At a fixed point, Y = rho * U is (approximately) dual feasible and is what the
certification step turns into a rigorous bound.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ADMMSettings:
    rho0: float = 0.25          # tuned with scale_objective=True (see README)
    tol: float = 1e-6           # on relative primal and dual residuals
    max_iter: int = 20000
    check_every: int = 50       # iterations between host-side convergence checks
    adaptive_rho: bool = True   # per-instance residual balancing
    mu: float = 10.0
    tau: float = 2.0
    # The interval between rho updates grows by this factor after each update
    # check, so rho eventually freezes and ADMM's convergence guarantee applies.
    # 1.0 = adapt at every check (can oscillate and stall).
    adapt_growth: float = 2.0
    relax: float = 1.0          # over-relaxation alpha in (0, 2)
    scale_objective: bool = True  # solve with C / ||C||_F, undo for the dual
    # PSD projection: "eigh" (exact), or factorization-free composite polynomial
    # filtering (Kang et al. 2025): "poly-single" (31 GEMMs) / "poly-half" (22 GEMMs);
    # "...-fused" evaluates the whole polynomial in one Pallas kernel per matrix
    # (padded n <= 64; larger n silently uses the unfused path).
    psd_projection: str = "eigh"
    poly_dtype: str | None = None  # compute dtype for poly (e.g. "float16"); None = solver dtype
    matmul_precision: str | None = None  # JAX: "default" (TF32 on Ampere+), "high", "highest"
    # Warm start (JAX backend): a cheaper projection for the first warm_iters iterations,
    # e.g. warm_projection="poly-half", warm_poly_dtype="float16", warm_iters=100.
    warm_projection: str | None = None
    warm_poly_dtype: str | None = None
    warm_iters: int = 0
    # Compaction (JAX backend): run with this many device slots; every check_every
    # iterations, finished instances leave and queued ones take their slots once at
    # least refill_frac of the slots are free. None = whole batch at once (masking).
    # "auto" = choose from the batch size and n (see auto_slots).
    slots: int | str | None = None
    refill_frac: float = 0.1
    # Eviction (JAX backend, every projection, so eigh and poly runs are comparable): an
    # instance leaves the batch when it STALLS (max(r, s) has not fallen by stall_factor
    # within the last stall_window iterations, after at least stall_min_iters), or at the
    # latest after fallback_after iterations. It is then finished by `rescue`:
    #   "eigh": ADMM with the eigh projection continues from the instance's current
    #           (X, Z, U, rho, iteration count) in a small batch after the main one.
    #           For an eigh run this changes only the scheduling, not the iterates.
    #   "MOSEK" / "CLARABEL" / "SCS": an interior-point solve in a pool of
    #           single-threaded worker processes (rescue_workers, default: CPU cores),
    #           started as soon as the instance is evicted, so it overlaps the rest of
    #           the batch. Its dual matrix goes through the same FP64 certificate.
    #           Meant for CPU runs, where the cores are free during the slow tail;
    #           needs CVXPY and the solver.
    # None disables eviction.
    fallback_after: int | None = 10000
    stall_window: int = 1000
    stall_factor: float = 0.5
    stall_min_iters: int = 1000
    rescue: str = "eigh"
    rescue_workers: int | None = None
    rescue_tol: float = 1e-8
    # Tail re-packing (JAX): once the queue is empty and at most repack_frac of the
    # slots are still active, the remaining instances continue (with their state) in a
    # smaller batch (next power of two >= their count, at least repack_min_slots).
    repack: bool = True
    repack_frac: float = 0.25
    repack_min_slots: int = 64
    # Masked instances (solve(mask=...)), X-step: "inside" averages each equality group over
    # its entries in S x S only, so the iterates are those of the standalone small SDP.
    # "all" averages over the whole template and leaves the entries outside S x S free
    # (Z = V there). Both have the same optimum; "all" is slower, because the free entries
    # carry the previous iterate into the average.
    mask_average: str = "inside"
    # Early stop on the certified bound (JAX): every cert_every iterations the active
    # instances are certified on CPU threads (overlapped with the device). An instance
    # stops when its certified bound is <= its target (solve(target=...), e.g. the
    # census threshold L + delta): rigorous, the bound proves what is needed.
    # cert_gap is a HEURISTIC: stop when bound - <C, X> <= cert_gap while the primal
    # residual is <= cert_max_r. <C, X> is not a lower bound (X is not PSD yet) and
    # overshoots, so the true gap can exceed cert_gap (I3322, 64 instances, FP64:
    # cert_gap 1e-2 with cert_max_r 1e-4 gave a true gap <= 3.4e-3 at level 1+AB but
    # up to 3.9e-2 at level 2). Bounds are always valid; only their tightness is not
    # guaranteed. None disables the check.
    cert_every: int | None = None
    cert_gap: float | None = None
    cert_max_r: float = 1e-4


# Batch-mode heuristic from the first T4 sweep (Kaggle, 2026-12): compaction costs
# more than it saves for small batches or tiny matrices (CHSH n = 5 converges almost
# uniformly), and wins 2-3x for B >= 256 at n >= 16.
AUTO_COMPACT_MIN_BATCH = 256
AUTO_COMPACT_MIN_N = 16
AUTO_COMPACT_DIV = 4


def auto_slots(B: int, n: int) -> int | None:
    """Slot count for settings.slots == "auto": None (masking) or B / AUTO_COMPACT_DIV."""
    if B >= AUTO_COMPACT_MIN_BATCH and n >= AUTO_COMPACT_MIN_N:
        return max(1, B // AUTO_COMPACT_DIV)
    return None


@dataclass
class ADMMResult:
    X: np.ndarray               # (B, n, n) affine-feasible iterate
    Z: np.ndarray               # (B, n, n) PSD iterate
    U: np.ndarray               # (B, n, n) scaled dual
    rho: np.ndarray             # (B,)
    iters: np.ndarray           # (B,) iterations each instance actually ran
    converged: np.ndarray       # (B,) bool
    r_rel: np.ndarray           # (B,) final relative primal residual
    s_rel: np.ndarray           # (B,) final relative dual residual
    primal_value: np.ndarray    # (B,) <C, X> + offset (approximate)
    scale: np.ndarray | None = None  # (B,) objective scale; dual of the original is scale*rho*U
    solve_time: float = 0.0     # seconds, excluding compilation
    compile_time: float = 0.0   # seconds, reported separately
    meta: dict = field(default_factory=dict)
    stopped_early: np.ndarray | None = None  # (B,) bool: stopped by the certified-bound check

    @property
    def dual_matrix(self) -> np.ndarray:
        """Y = scale * rho * U in float64, the input to certification."""
        f = self.rho.astype(np.float64)
        if self.scale is not None:
            f = f * self.scale.astype(np.float64)
        return f[:, None, None] * self.U.astype(np.float64)
