"""Row masks for heterogeneous batches (PASC27 phase 2).

A mask m in {0,1}^n over the rows of a template MomentStructure selects the row set S of
one instance: its relaxation requires only the principal block X_SS to be PSD. The
level-1 rows (identity and single operators) must always be in S: then PSD of X_SS
implies X_ii <= 1 and |X_ij| <= 1 on S (for a row XY, <XY, XY> and <Y, XY> are the same
moment, bounded by <Y> <= 1), which the certificate's trace and moment bounds use, and
every Bell coefficient (a level-1 moment) lies inside the S x S block.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

from .moment import MomentStructure, build_from_words
from .operators import generating_words, normalize_level
from .reduce import reduce_word


def n_level1(ms: MomentStructure) -> int:
    """Number of level-1 rows (identity + single operators); they lead every template."""
    k = 1 + sum(len(w) == 1 for w in ms.words)
    assert all(len(w) <= 1 for w in ms.words[:k]), "level-1 rows must lead the template"
    return k


def level_mask(template: MomentStructure, level) -> np.ndarray:
    """(n,) bool: the template rows that are words of `level` (e.g. 1+AB inside L2)."""
    words = set(generating_words(template.scenario, normalize_level(level)))
    m = np.array([w in words for w in template.words])
    if m.sum() != len(words):
        raise ValueError(f"level {level} is not contained in the template")
    return m


def mask_from_words(template: MomentStructure, base="1", extra: Iterable = ()) -> np.ndarray:
    """(n,) bool: the rows of level `base` plus the given extra words (tuples of operators,
    reduced before lookup) or row indices."""
    m = level_mask(template, base)
    pos = {w: i for i, w in enumerate(template.words)}
    for e in extra:
        if isinstance(e, (int, np.integer)):
            m[int(e)] = True
        else:
            r = reduce_word(tuple(e))
            if r not in pos:
                raise KeyError(f"word {e} is not a row of the template")
            m[pos[r]] = True
    return m


def check_masks(template: MomentStructure, mask: np.ndarray) -> np.ndarray:
    """Validate a (B, n) mask: boolean, right width, level-1 rows always present."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != template.n:
        raise ValueError(f"mask must have shape (B, {template.n})")
    if not mask[:, : n_level1(template)].all():
        raise ValueError("every mask must contain the level-1 rows")
    return mask


def restrict(template: MomentStructure, rows) -> MomentStructure:
    """The stand-alone moment structure of the row subset (bool mask or indices): the
    relaxation an instance with this mask solves. For reference solvers and tests."""
    rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
    words: List = [template.words[i] for i in rows]
    return build_from_words(template.scenario, words, level=f"{template.level}[{len(words)} rows]")


def escalate_state(template: MomentStructure, state: dict, old_mask: np.ndarray,
                   new_mask: np.ndarray, rho_mode: str = "reset", rho0: float = 1.0) -> dict:
    """Warm start for in-place escalation (old_mask ⊆ new_mask, same template): keep the
    iterate on the old rows and fill the new entries of X and Z, those of the new S×S block
    outside the old one, from the equality groups where the old block determines them (the
    group's mean over its entries inside the old block), else from Gamma0 = I. New dual
    entries U are 0. rho_mode "keep" keeps each instance's rho; "reset" sets rho0 and
    rescales U so that the dual matrix Y ∝ rho * U is unchanged.

    state: dict of (B, n, n) "X", "Z", "U" and (B,) "rho" (solver-scaled, as returned by a
    masked solve); returns a new dict (iters reset to 0) for BatchedADMM.solve(init=...)."""
    old_mask = np.asarray(old_mask, bool)
    new_mask = np.asarray(new_mask, bool)
    if np.any(old_mask & ~new_mask):
        raise ValueError("the new mask must contain the old one")
    X, Z, U = (np.array(state[k], dtype=np.float64) for k in ("X", "Z", "U"))
    rho = np.array(state["rho"], dtype=np.float64)
    B, n = old_mask.shape
    G, cls = template.G, template.cls
    inside = old_mask[:, :, None] & old_mask[:, None, :]
    new = new_mask[:, :, None] & new_mask[:, None, :] & ~inside
    idx = (np.arange(B)[:, None, None] * G + cls[None]).ravel()
    w = inside.ravel().astype(np.float64)
    cnt = np.bincount(idx, w, B * G).reshape(B, G)
    eye = np.broadcast_to(np.eye(n), (B, n, n))
    for A in (X, Z):
        sums = np.bincount(idx, (A * inside).ravel(), B * G).reshape(B, G)
        mean = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0)
        fill = np.take_along_axis(mean, np.broadcast_to(cls.ravel(), (B, n * n)), 1).reshape(B, n, n)
        det = np.take_along_axis(cnt, np.broadcast_to(cls.ravel(), (B, n * n)), 1).reshape(B, n, n) > 0
        A[new & det] = fill[new & det]
        A[new & ~det] = eye[new & ~det]
    U[new] = 0.0
    if rho_mode == "reset":
        U *= (rho / rho0)[:, None, None]
        rho = np.full(B, rho0)
    elif rho_mode != "keep":
        raise ValueError("rho_mode must be 'reset' or 'keep'")
    return {"X": X, "Z": Z, "U": U, "rho": rho, "iters": np.zeros(B, np.int32)}
