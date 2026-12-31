r"""Batched see-saw: explicit quantum strategies, and the proven inner points they give.

Bell expression in correlator form, d0 + a.<A_x> + b.<B_y> + sum c_xy <A_x B_y>, two outcomes.
A strategy on C^d x C^d is (Psi, A_x, B_y) with Psi the d x d coefficient matrix of the
state, so <A (x) B> = tr(Psi^* A Psi B^T). Each step maximizes over one block exactly:

    A_x = sign( Psi (a_x 1 + sum_y c_xy B_y^T) Psi^* )
    B_y = sign( (Psi^* (b_y 1 + sum_x c_xy A_x) Psi)^T )
    Psi = top eigenvector of the Bell operator,

so the value never decreases. Batched over instances x random restarts in JAX.

Rigor (strategy_points). A stored strategy is turned into a point of the quantum set with a
coordinatewise error bound, using only FP64 and proven steps:

  * the stored A is made exactly Hermitian, and eta with ||A||_2 <= 1 + eta is proven by the
    Cholesky test on the real embedding [[Re, -Im], [Im, Re]] of A and -A;
  * A / (1 + eta) has norm <= 1, so it is a valid binary observable (a POVM; by Naimark also
    a projective one in a larger space), and the state is Psi / ||Psi||_F. The exact point
    y_true of this strategy is in the quantum set, hence in Q_k for every level k;
  * |y_true - y_computed| <= e: replacing A by A / (1 + eta) moves a marginal by at most eta
    and a correlator by at most 2 eta + eta^2. Evaluating the traces costs at most gamma_K times the
    sum of the moduli of all terms, where a term passes at most K = 4 d^2 + 16 d + 16 real roundings
    in any order of summation (einsum may add the d^2 products of a triple sum one by one), and
    sum |Psi_ji| |A_jk| |Psi_kl| |B_il| <= (1 + eta)^2 (sum |Psi|)^2 <= (1 + eta)^2 d^2 ||Psi||_F^2.
"""
from __future__ import annotations

import numpy as np

from ..certify.verified import gamma, verified_lam_max


def _sign_fn(jnp, H):
    w, V = jnp.linalg.eigh(0.5 * (H + jnp.conj(jnp.swapaxes(H, -1, -2))))
    s = jnp.where(w >= 0, 1.0, -1.0).astype(w.dtype)
    return (V * s[..., None, :]) @ jnp.conj(jnp.swapaxes(V, -1, -2))


_FNS: dict = {}


def _seesaw_fn(ma: int, mb: int, d: int, iters: int):
    key = (ma, mb, d, iters)
    if key not in _FNS:
        import jax
        import jax.numpy as jnp
        T = lambda M: jnp.swapaxes(M, -1, -2)
        H = lambda M: jnp.conj(T(M))
        eye = jnp.eye(d)

        def one(a, b, c, Psi, B):                      # one instance, one restart
            def body(_, s):
                Psi, A, B, _ = s
                RA = a[:, None, None] * eye + jnp.einsum("xy,yij->xji", c, B)
                A = _sign_fn(jnp, Psi @ RA @ H(Psi))
                RB = b[:, None, None] * eye + jnp.einsum("xy,xij->yij", c, A)
                B = _sign_fn(jnp, T(H(Psi) @ RB @ Psi))
                W = (jnp.einsum("xij,kl->ikjl", a[:, None, None] * A, eye)
                     + jnp.einsum("ij,ykl->ikjl", eye, b[:, None, None] * B)
                     + jnp.einsum("xy,xij,ykl->ikjl", c, A, B)).reshape(d * d, d * d)
                w, V = jnp.linalg.eigh(0.5 * (W + H(W)))
                return V[:, -1].reshape(d, d), A, B, w[-1]
            A0 = jnp.zeros((ma, d, d), Psi.dtype)
            return jax.lax.fori_loop(0, iters, body, (Psi, A0, B, jnp.asarray(0.0, a.dtype)))

        @jax.jit
        def f(a, b, c, Psi, B):                        # (N, ...), restarts (N, R, ...)
            P, A, Bo, v = jax.vmap(jax.vmap(one, (None, None, None, 0, 0)))(a, b, c, Psi, B)
            r = jnp.argmax(v, axis=1)
            pick = lambda Z: jnp.take_along_axis(Z, r.reshape((-1,) + (1,) * (Z.ndim - 1)), 1)[:, 0]
            return pick(P), pick(A), pick(Bo), pick(v)
        _FNS[key] = f
    return _FNS[key]


def seesaw(sc, d_vec: np.ndarray, dim: int = 2, restarts: int = 16, iters: int = 60, seed: int = 0,
           chunk: int = 256):
    """Best strategy per instance for correlator-form directions d_vec (N, m).
    Returns (Psi (N, d, d), A (N, mA, d, d), B (N, mB, d, d), value (N,)); value excludes d0.
    Start states depend only on (seed, chunk position), so runs are reproducible."""
    import jax.numpy as jnp
    ma, mb = sc.inputs_a, sc.inputs_b
    d_vec = np.atleast_2d(np.asarray(d_vec, dtype=np.float64))
    N = len(d_vec)
    f = _seesaw_fn(ma, mb, dim, iters)
    out = []
    for s in range(0, N, chunk):
        D = d_vec[s:s + chunk]
        n = len(D)
        if N > chunk and n < chunk:                      # one compiled shape
            D = np.concatenate([D, np.zeros((chunk - n, D.shape[1]))])
        nrm = np.maximum(np.abs(D).sum(1, keepdims=True), 1e-300)
        Dn = D / nrm
        rng = np.random.default_rng([seed, s])
        g = lambda *sh: rng.standard_normal(sh) + 1j * rng.standard_normal(sh)
        Psi = g(len(D), restarts, dim, dim)
        Psi /= np.linalg.norm(Psi, axis=(-2, -1), keepdims=True)
        B = g(len(D), restarts, mb, dim, dim)
        w, V = np.linalg.eigh(B + np.conj(np.swapaxes(B, -1, -2)))
        B = (V * np.where(w >= 0, 1.0, -1.0)[..., None, :]) @ np.conj(np.swapaxes(V, -1, -2))
        r = f(jnp.asarray(Dn[:, :ma]), jnp.asarray(Dn[:, ma:ma + mb]),
              jnp.asarray(Dn[:, ma + mb:].reshape(-1, ma, mb)), jnp.asarray(Psi), jnp.asarray(B))
        P, A, Bo, v = (np.asarray(x)[:n] for x in r)
        out.append((P, A, Bo, v * nrm[:n, 0]))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))


def seesaw_native(sc, d_vec: np.ndarray, dim: int = 2, restarts: int = 16, iters: int = 60, seed: int = 0,
                  enough: np.ndarray | None = None, threads: int | None = None, ids: np.ndarray | None = None):
    """The same search in native code with threads (native/seesaw.c); returns the tuple of
    ``seesaw``. enough: optional (N,); an instance stops once its value reaches it. ids: optional
    (N,) integers that name the instances; start states depend on (seed, id, restart) only, so a
    result does not depend on batch size, order or threads (default: the position in d_vec). Falls back to ``seesaw`` if the
    kernel is not available."""
    import ctypes
    import os
    from ..native import library
    lib = library()
    d_vec = np.ascontiguousarray(np.atleast_2d(d_vec), dtype=np.float64)
    if lib is None:
        return seesaw(sc, d_vec, dim, restarts, iters, seed)
    N, ma, mb = len(d_vec), sc.inputs_a, sc.inputs_b
    nrm = np.maximum(np.abs(d_vec).sum(1), 1e-300)
    cf = np.ascontiguousarray(d_vec / nrm[:, None])
    stop = np.full(N, np.inf) if enough is None else np.ascontiguousarray(np.asarray(enough, float) / nrm)
    Psi = np.zeros((N, dim, dim), np.complex128)
    A, B = np.zeros((N, ma, dim, dim), np.complex128), np.zeros((N, mb, dim, dim), np.complex128)
    val, used = np.zeros(N), np.zeros(N, np.int32)
    ids = np.arange(N, dtype=np.uint64) if ids is None else np.ascontiguousarray(ids, dtype=np.uint64)
    if ids.shape != (N,):
        raise ValueError(f"ids must have shape {(N,)}, got {ids.shape}")
    P = lambda a, t=ctypes.c_double: a.ctypes.data_as(ctypes.POINTER(t))
    if N and lib.npa_seesaw(N, ma, mb, dim, restarts, iters, ctypes.c_uint64(seed * 1000003 + 17), P(ids, ctypes.c_uint64), P(cf), P(stop),
                            threads or os.cpu_count() or 1, P(Psi), P(A), P(B), P(val), P(used, ctypes.c_int32)):
        raise ValueError("see-saw: local dimension 1 to 4 and at most 16 inputs per party")
    return Psi, A, B, val * nrm


def _norm_excess(A: np.ndarray) -> np.ndarray:
    """Proven eta >= 0 with ||A||_2 <= 1 + eta for exactly Hermitian A (..., d, d)."""
    sh = A.shape[:-2]
    d = A.shape[-1]
    A = A.reshape(-1, d, d)
    E = np.block([[A.real, -A.imag], [A.imag, A.real]])
    top = np.maximum(verified_lam_max(E)[1], verified_lam_max(-E)[1])
    return np.nextafter(np.maximum(top - 1.0, 0.0), np.inf).reshape(sh)


def strategy_points(Psi: np.ndarray, A: np.ndarray, B: np.ndarray):
    """(y (N, m), e (N,)): correlator vectors of the strategies and proven error bounds
    (inf-norm distance to an exact point of the quantum set); see the module docstring."""
    Psi = np.asarray(Psi, dtype=np.complex128)
    herm = lambda M: 0.5 * (M + np.conj(np.swapaxes(M, -1, -2)))
    A, B = herm(np.asarray(A, dtype=np.complex128)), herm(np.asarray(B, dtype=np.complex128))
    N, d = len(Psi), Psi.shape[-1]
    eta = np.maximum(_norm_excess(A).max(axis=1), _norm_excess(B).max(axis=1))
    n2 = (Psi.real ** 2 + Psi.imag ** 2).sum(axis=(1, 2))
    Ph = np.conj(np.swapaxes(Psi, -1, -2))
    PAP = np.einsum("nij,nxjk,nkl->nxil", Ph, A, Psi)               # Psi^* A_x Psi
    EA = np.einsum("nxii->nx", PAP).real
    EB = np.einsum("nij,nyij->ny", Ph @ Psi, B).real                # tr(Psi^* Psi B^T)
    EAB = np.einsum("nxij,nyij->nxy", PAP, B).real
    y = np.concatenate([EA, EB, EAB.reshape(N, -1)], axis=1) / n2[:, None]
    # sum |terms| <= d^2 (1 + eta)^2 n2 and at most 4 d^2 + 16 d + 16 roundings per term (docstring)
    ev = 2 * gamma(4 * d * d + 16 * d + 16) * d ** 2 * (1 + eta) ** 2
    e = np.nextafter((2 * eta + eta ** 2 + ev) * (1 + 1e-12), np.inf)
    return y, e


def proven_lower(sc, cg: np.ndarray, Psi: np.ndarray, A: np.ndarray, B: np.ndarray):
    """(value (N,), y, e): proven lower bounds on the quantum values of the CG vectors cg (N, n_cg)
    from one strategy each, and the points of strategy_points. -inf where a strategy is not finite."""
    from .geometry import cg_to_corr
    from .library import safe_sum_down
    ok = np.isfinite(Psi).all((1, 2)) & np.isfinite(A).all((1, 2, 3)) & np.isfinite(B).all((1, 2, 3))
    d0, d, err = cg_to_corr(sc, cg)
    y, e = np.zeros_like(d), np.full(len(d), np.inf)
    if ok.any():
        y[ok], e[ok] = strategy_points(Psi[ok], A[ok], B[ok])
    out = np.full(len(d), -np.inf)
    ok &= np.isfinite(y).all(1) & np.isfinite(e)
    a = np.abs(d[ok])
    m = a.sum(1) * e[ok] + 4 * gamma(d.shape[1] + 2) * (a * np.abs(y[ok])).sum(1)
    out[ok] = safe_sum_down(d0[ok], (d[ok] * y[ok]).sum(1), -m, -err[ok])
    return out, y, e
