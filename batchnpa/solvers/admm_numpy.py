"""NumPy implementation of batched ADMM.

Same algorithm, masking and stopping rule as the JAX backend.  Used for tests,
as a debugging oracle, and on machines without JAX.  Not tuned for speed.
"""
from __future__ import annotations

import time

import numpy as np

from ..builder.moment import MomentStructure
from .common import ADMMResult, ADMMSettings


def proj_affine(V: np.ndarray, ms: MomentStructure) -> np.ndarray:
    """Frobenius projection onto the affine set: average each group, fix constants."""
    B, n, _ = V.shape
    flat = ms.cls.ravel()
    onehot = np.zeros((n * n, ms.G), dtype=V.dtype)
    onehot[np.arange(n * n), flat] = 1.0
    means = (V.reshape(B, n * n) @ onehot) / ms.counts
    means[:, ms.fixed_mask] = ms.fixed_vals[ms.fixed_mask]
    return means[:, flat].reshape(B, n, n)


def proj_psd(V: np.ndarray) -> np.ndarray:
    """Frobenius projection onto the PSD cone, batched over the first axis."""
    V = 0.5 * (V + np.swapaxes(V, -1, -2))
    w, Q = np.linalg.eigh(V)
    return (Q * np.maximum(w, 0.0)[:, None, :]) @ np.swapaxes(Q, -1, -2)


def objective_scale(C: np.ndarray, enabled: bool = True) -> np.ndarray:
    """Per-instance ||C||_F (1 where disabled or C = 0)."""
    if not enabled:
        return np.ones(C.shape[0])
    nrm = np.sqrt(np.sum(np.asarray(C, np.float64) ** 2, axis=(-2, -1)))
    return np.where(nrm > 0, nrm, 1.0)


def _fro(M):
    return np.sqrt(np.sum(M * M, axis=(-2, -1)))


def solve(ms: MomentStructure, C: np.ndarray, offset: np.ndarray | None = None,
          settings: ADMMSettings | None = None, dtype=np.float64) -> ADMMResult:
    st = settings or ADMMSettings()
    C_orig = np.asarray(C, dtype=np.float64)
    B, n, _ = C_orig.shape
    offset = np.zeros(B) if offset is None else np.asarray(offset, dtype=np.float64)
    scale = objective_scale(C_orig, st.scale_objective)
    C = (C_orig / scale[:, None, None]).astype(dtype)

    X = np.zeros_like(C)
    Z = np.zeros_like(C)
    U = np.zeros_like(C)
    rho = np.full(B, st.rho0, dtype=dtype)
    done = np.zeros(B, dtype=bool)
    iters = np.zeros(B, dtype=np.int64)
    r = np.full(B, np.inf)
    s = np.full(B, np.inf)
    a = st.relax
    if st.psd_projection == "eigh":
        project = proj_psd
    else:
        from .polyproj import proj_psd_poly_numpy
        variant = st.psd_projection.replace("-fused", "")  # same maths as the fused GPU kernel
        project = lambda V: proj_psd_poly_numpy(V, variant, st.poly_dtype)
    next_adapt, interval = st.check_every, float(st.check_every)

    t0 = time.perf_counter()
    for k in range(st.max_iter):
        act = ~done
        if not act.any():
            break
        Ca, Za, Ua, rh = C[act], Z[act], U[act], rho[act]
        Xn = proj_affine(Za - Ua + Ca / rh[:, None, None], ms)
        Xh = Xn if a == 1.0 else a * Xn + (1.0 - a) * Za
        Zn = project(Xh + Ua)
        Un = Ua + Xh - Zn
        r[act] = _fro(Xn - Zn) / np.maximum(1.0, np.maximum(_fro(Xn), _fro(Zn)))
        s[act] = rh * _fro(Zn - Za) / np.maximum(1.0, rh * _fro(Un))
        X[act], Z[act], U[act] = Xn, Zn, Un
        iters[act] += 1

        if (k + 1) % st.check_every == 0:
            done |= (r <= st.tol) & (s <= st.tol)
            if st.adaptive_rho and k + 1 >= next_adapt:
                interval *= st.adapt_growth
                next_adapt = k + 1 + int(round(interval))
                up = ~done & (r > st.mu * s)
                down = ~done & (s > st.mu * r)
                f = np.where(up, st.tau, np.where(down, 1.0 / st.tau, 1.0)).astype(dtype)
                rho *= f
                U /= f[:, None, None]
    done |= (r <= st.tol) & (s <= st.tol)
    solve_time = time.perf_counter() - t0

    primal = np.einsum("bij,bij->b", C_orig, X.astype(np.float64)) + offset
    return ADMMResult(X=X, Z=Z, U=U, rho=rho, iters=iters, converged=done, r_rel=r, s_rel=s,
                      primal_value=primal, scale=scale, solve_time=solve_time,
                      meta={"backend": "numpy", "dtype": np.dtype(dtype).name,
                            "psd_projection": st.psd_projection, "poly_dtype": st.poly_dtype})
