"""Proven two-sided intervals for a batch, spread over threads."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..builder.moment import MomentStructure
from .bounds import _certify_chunk, check_rows
from .inner import certify_lower


def certify_interval(ms: MomentStructure, C: np.ndarray, w: np.ndarray, offset, y: np.ndarray, Y: np.ndarray,
                     G0: np.ndarray, mu: float, mask: np.ndarray | None = None, workers: int | None = None,
                     chunk: int = 256):
    """(lower, upper): certify_lower for the moments y and the certified upper bound for the
    dual matrices Y. C and w may have a leading dimension of 1 (one objective, many masks).
    The LAPACK calls release the GIL, so threads are enough."""
    B = len(y)
    if mask is None:                                        # masks are checked chunk by chunk
        check_rows(ms)
    offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), (B,))
    C = np.broadcast_to(C, (B,) + C.shape[-2:])
    w = np.broadcast_to(np.atleast_2d(w), (B, ms.G))
    lower, upper = np.empty(B), np.empty(B)

    def job(s):
        q = slice(s, s + chunk)
        m = None if mask is None else np.asarray(mask[q], dtype=bool)
        upper[q] = _certify_chunk(ms, C[q], offset[q], Y[q], m)["bound"]
        lower[q] = certify_lower(ms, w[q], offset[q], y[q], G0, mu, m)

    starts = range(0, B, chunk)
    workers = min(len(starts), workers or os.cpu_count() or 1)
    if workers <= 1:
        for s in starts:
            job(s)
    else:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(job, starts))
    return lower, upper
