r"""Exact sums of squares on a face: turning a numerical dual matrix into a proof of "value <= 0" with no error.

A dual matrix Z >= 0 proves c <= 0 if the coefficients of c + sum Z_ij w_i^* w_j are all exactly zero. At a tight
inequality Z must vanish on the word vectors of every optimal strategy, so its rank drops and rounding it
breaks positivity. The cure is facial reduction: if K spans the kernel of Z and its entries are recognized as simple
fractions, write Z = T H T^T with the integer columns of T spanning the orthogonal complement of K. Now H is positive
definite with room to spare, the conditions on Z are a linear system with integer coefficients for H, and that
system can be solved exactly next to the numerical H. The checker needs T, H and nothing else.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

PRIME = 94906247                                   # products of two residues, 900 of them added, stay below 2^63


def rational_kernel(Z: np.ndarray, dim: int, denominators=(1, 2, 3, 4, 6, 12), tol=2e-2):
    """(integer matrix with ``dim`` rows spanning the numerical kernel of Z, recognition error): the reduced row
    echelon form of the ``dim`` smallest eigenvectors, recognized with the smallest common denominator."""
    A = np.linalg.eigh(Z)[1][:, :dim].T.copy()
    r = 0
    for c in range(A.shape[1]):
        if r == dim:
            break
        k = r + int(np.abs(A[r:, c]).argmax())
        if abs(A[k, c]) < tol:
            continue
        A[[r, k]] = A[[k, r]]
        A[r] /= A[r, c]
        o = np.arange(dim) != r
        A[o] -= A[o, c][:, None] * A[r]
        r += 1
    for q in denominators:
        e = np.abs(A * q - np.rint(A * q)).max() / q
        if e < 0.1 / q:
            return np.rint(A * q).astype(np.int64), float(e)
    raise ValueError("the kernel is not spanned by simple fractions")


def orthogonal(K: np.ndarray) -> np.ndarray:
    """Integer matrix whose columns span { v : K v = 0 }, by exact elimination."""
    A = [[Fraction(int(x)) for x in r] for r in np.atleast_2d(K)]
    n, piv, r = len(A[0]), [], 0
    for c in range(n):
        k = next((i for i in range(r, len(A)) if A[i][c]), None)
        if k is None:
            continue
        A[r], A[k] = A[k], A[r]
        p = A[r][c]
        A[r] = [x / p for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c]:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[r])]
        piv.append(c)
        r += 1
        if r == len(A):
            break
    cols = []
    for f in (c for c in range(n) if c not in piv):
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for i, c in enumerate(piv):
            v[c] = -A[i][f]
        q = np.lcm.reduce([x.denominator for x in v])
        cols.append([int(x * int(q)) for x in v])
    return np.array(cols, dtype=np.int64).T


def _eliminate(M: np.ndarray, order: np.ndarray):
    """Independent rows and columns of an integer matrix modulo PRIME; columns are tried in ``order``."""
    A, p = np.mod(M, PRIME).astype(np.int64), PRIME
    row, rows, cols = np.arange(len(A)), [], []
    r = 0
    for c in order:
        k = np.flatnonzero(A[r:, c])
        if not len(k):
            continue
        k = k[0] + r
        A[[r, k]], row[[r, k]] = A[[k, r]], row[[k, r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, p) % p
        o = np.flatnonzero(A[:, c])
        o = o[o > r]
        A[o] = (A[o] - A[o, c][:, None] * A[r] % p) % p
        cols.append(int(c))
        r += 1
        if r == len(A):
            break
    return row[:r], np.array(cols)


def _inverse_mod(M: np.ndarray):
    p, n = PRIME, len(M)
    A = np.concatenate([np.mod(M, p), np.eye(n, dtype=np.int64)], 1).astype(np.int64)
    for c in range(n):
        k = c + int(np.flatnonzero(A[c:, c])[0])
        A[[c, k]] = A[[k, c]]
        A[c] = A[c] * pow(int(A[c, c]), -1, p) % p
        o = np.flatnonzero(A[:, c])
        o = o[o != c]
        A[o] = (A[o] - A[o, c][:, None] * A[c] % p) % p
    return A[:, n:]


def _fraction(x: int, m: int):
    """The fraction a / b = x mod m with |a|, b <= sqrt(m / 2)."""
    from math import isqrt
    bound, a, b, u, v = isqrt(m // 2), m, x % m, 0, 1
    while b > bound:
        q = a // b
        a, b, u, v = b, a - q * b, v, u - q * v
    if v == 0 or abs(v) > bound:
        raise ArithmeticError("no fraction of the expected size")
    return Fraction(b, v) if v > 0 else Fraction(-b, -v)


def solve_integer(M: np.ndarray, b: list) -> list:
    """Exact solution of a regular integer system by p-adic lifting (Dixon 1982)."""
    M = np.asarray(M, dtype=np.int64)
    inv, n = _inverse_mod(M), len(M)
    bits = sum(0.5 * np.log2(float((r.astype(float) ** 2).sum())) for r in M) + max(1, max(abs(x) for x in b)).bit_length()
    res, x, m = [int(t) for t in b], [0] * n, 1
    Mo = M.astype(object)
    while m.bit_length() < 2 * bits + 64:
        d = np.mod(inv * np.array([t % PRIME for t in res], dtype=np.int64), PRIME).sum(1) % PRIME
        x = [a + int(q) * m for a, q in zip(x, d)]
        res = [(a - int(t)) // PRIME for a, t in zip(res, Mo @ d.astype(object))]
        m *= PRIME
    return [_fraction(t, m) for t in x]


def complete(T: np.ndarray, forms: np.ndarray, target: list, H0: np.ndarray, bits: int = 40):
    """Exact symmetric H (Fractions) next to H0 with <F_l, T H T^T> = target_l for all l. forms (L, n, n) are the
    integer matrices F_l. ValueError if the system has no solution."""
    k = T.shape[1]
    i, j = np.triu_indices(k)
    G = np.einsum("ap,lab,bq->lpq", T, forms, T, optimize=True).astype(np.int64)
    G = G + G.transpose(0, 2, 1)
    M = np.where(i == j, G[:, i, j] // 2, G[:, i, j])                          # weight of H_ij, i <= j
    h = [Fraction(int(round(float(x) * 2 ** bits)), 2 ** bits) for x in H0[i, j]]
    from scipy.linalg import qr
    order = qr(M.astype(float), mode="r", pivoting=True)[1]                    # well-conditioned columns first
    rows, cols = _eliminate(M, order)
    scale = 2 ** bits
    nz = [np.flatnonzero(r) for r in M]
    res = [Fraction(t) - sum(int(M[l, c]) * h[c] for c in nz[l]) for l, t in enumerate(target)]
    den = int(np.lcm.reduce([int(Fraction(t).denominator) for t in target])) * scale
    x = solve_integer(M[np.ix_(rows, cols)], [int(res[l] * den) for l in rows])
    for c, v in zip(cols, x):
        h[c] += v / den
    for l, t in enumerate(target):
        if sum(int(M[l, c]) * h[c] for c in nz[l]) != t:
            raise ValueError("the linear conditions have no common solution on this face")
    H = [[Fraction(0)] * k for _ in range(k)]
    for a, b, v in zip(i, j, h):
        H[a][b] = H[b][a] = v
    return H


def positive_definite(H) -> bool:
    """Exact test by fraction-free elimination of the integer multiple of H."""
    from math import lcm
    q = lcm(*(x.denominator for r in H for x in r))
    A = [[int(x * q) for x in r] for r in H]
    last = 1
    for k in range(len(A)):
        if A[k][k] <= 0:
            return False
        for i in range(k + 1, len(A)):
            for j in range(k + 1, len(A)):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // last
        last = A[k][k]
    return True
