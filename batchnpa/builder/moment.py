"""Moment-matrix structure shared by every instance of a batch.

Entry (i, j) of the moment matrix is <S_i^dagger S_j>.  Entries whose words
reduce to the same canonical word form one equality group.  Groups whose word
is zero or the identity are *fixed* (value 0 or 1); all others are *free*.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .operators import Scenario, generating_words, normalize_level
from .reduce import Word, canonical, dagger, reduce_word

_ZERO = "zero"  # dict key for the zero word (never compared with tuples)


@dataclass
class MomentStructure:
    scenario: Scenario
    level: str
    words: List[Word]
    cls: np.ndarray          # (n, n) int32 group id of each entry
    counts: np.ndarray       # (G,) number of entries per group
    group_words: List[Optional[Word]]  # canonical word per group, None = zero
    fixed_mask: np.ndarray   # (G,) bool
    fixed_vals: np.ndarray   # (G,) float64, 0 where free

    @property
    def n(self) -> int:
        return len(self.words)

    @property
    def G(self) -> int:
        return len(self.group_words)

    def group_of(self, word: Word) -> int:
        """Group id of an (unreduced) word; KeyError if it is not in the matrix."""
        r = reduce_word(word)
        key = _ZERO if r is None else canonical(r)
        return self._index[key]


def build_moment_structure(sc: Scenario, level) -> MomentStructure:
    level = normalize_level(level)
    return build_from_words(sc, generating_words(sc, level), level)


def build_from_words(sc: Scenario, words: List[Word], level: str = "custom") -> MomentStructure:
    """Moment structure indexed by an explicit list of (reduced, distinct) words, e.g. a
    subset of a level's rows: the relaxation restricted to those rows."""
    words = list(words)
    n = len(words)
    index: dict = {}
    group_words: List[Optional[Word]] = []
    cls = np.empty((n, n), dtype=np.int32)
    for i, wi in enumerate(words):
        di = dagger(wi)
        for j in range(i, n):
            r = reduce_word(di + words[j])
            key = _ZERO if r is None else canonical(r)
            g = index.get(key)
            if g is None:
                g = len(group_words)
                index[key] = g
                group_words.append(None if r is None else key)
            cls[i, j] = cls[j, i] = g
    G = len(group_words)
    counts = np.bincount(cls.ravel(), minlength=G).astype(np.int64)
    fixed_mask = np.array([w is None or w == () for w in group_words], dtype=bool)
    fixed_vals = np.array([1.0 if w == () else 0.0 for w in group_words], dtype=np.float64)
    ms = MomentStructure(sc, level, words, cls, counts, group_words, fixed_mask, fixed_vals)
    ms._index = index
    return ms
