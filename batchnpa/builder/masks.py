"""Row masks: many relaxations of different size inside one moment-matrix template.

A mask m in {0,1}^n selects the rows S of a template (e.g. level 2 of 3322, n = 28). The
masked instance is the relaxation indexed by the words of S only: X_SS PSD, every entry
outside S x S free. See certify.bounds for the certificate and solvers.admm_jax for the
masked projection.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .moment import MomentStructure
from .operators import generating_words
from .reduce import Word, reduce_word


def _row(ms: MomentStructure, word: Word) -> int:
    w = reduce_word(tuple(word))
    try:
        return ms.words.index(w)
    except ValueError:
        raise KeyError(f"word {word!r} does not index a row of level {ms.level}") from None


def suffix_closed(ms: MomentStructure, mask: np.ndarray) -> np.ndarray:
    """(B,) bool: each row set contains the identity and, with every word, the word without
    its first letter *of either party* for which the moment bounds of certify.bounds need
    it. For w = l v the proof only needs one letter l whose removal leaves a word of S."""
    mask = np.atleast_2d(np.asarray(mask, dtype=bool))
    ok = mask[:, ms.words.index(())].copy()
    for i, w in enumerate(ms.words):
        if not w:
            continue
        parents = set()
        for party in {op[0] for op in w}:       # Alice's and Bob's letters commute
            k = next(k for k, op in enumerate(w) if op[0] == party)
            v = w[:k] + w[k + 1:]
            if v in ms.words:
                parents.add(ms.words.index(v))
        has = mask[:, sorted(parents)].any(axis=1) if parents else np.zeros(len(mask), bool)
        ok &= ~mask[:, i] | has
    return ok


def level_mask(ms: MomentStructure, level) -> np.ndarray:
    """(n,) bool mask of a named lower level ("1", "1+AB", ...) inside the template."""
    m = np.zeros(ms.n, dtype=bool)
    m[[_row(ms, w) for w in generating_words(ms.scenario, level)]] = True
    return m


def mask_from_words(ms: MomentStructure, base="1", extra: Iterable[Word] = ()) -> np.ndarray:
    """(n,) bool mask: the rows of level ``base`` plus the given words."""
    m = level_mask(ms, base)
    m[[_row(ms, w) for w in extra]] = True
    if not suffix_closed(ms, m)[0]:
        raise ValueError("the row set is not closed under dropping a letter; the moment "
                         "bounds of the certificate would not hold")
    return m


def candidate_rows(ms: MomentStructure, base="1") -> np.ndarray:
    """Template rows that are not in level ``base``: the candidates of moment selection
    (21 for 3322, level 1 -> level 2)."""
    return np.flatnonzero(~level_mask(ms, base))


def masks_from_bits(ms: MomentStructure, bits: Sequence[int], base="1") -> np.ndarray:
    """(B, n) bool masks: level ``base`` plus candidate row j wherever bit j is set."""
    rows = candidate_rows(ms, base)
    bits = np.asarray(bits, dtype=np.uint64)
    out = np.tile(level_mask(ms, base), (len(bits), 1))
    out[:, rows] = (bits[:, None] >> np.arange(len(rows), dtype=np.uint64)) & np.uint64(1) != 0
    return out


def restrict_objective(ms: MomentStructure, C: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Move each group's objective weight onto its entries inside S x S (evenly), which
    leaves <C, X> unchanged on the affine set. ValueError if a group with nonzero weight
    has no entry there: the masked relaxation would then be unbounded."""
    from ..certify.bounds import group_sums
    C = np.asarray(C, dtype=np.float64)
    M = mask[:, :, None] & mask[:, None, :]
    cnt = group_sums(ms, M.astype(np.float64))
    w = group_sums(ms, C)
    if np.any((cnt == 0) & (w != 0)):
        raise ValueError("the objective uses a moment outside the masked block")
    per_entry = (w / np.maximum(cnt, 1))[:, ms.cls.ravel()].reshape(C.shape)
    return np.where(M, per_entry, 0.0)
