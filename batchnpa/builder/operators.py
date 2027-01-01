"""Scenarios, Collins–Gisin operator lists and NPA levels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .reduce import ALICE, BOB, Word, reduce_word

LEVELS = ("1", "1+AB", "2")


@dataclass(frozen=True)
class Scenario:
    """Bipartite Bell scenario: inputs and outputs per party."""

    inputs_a: int
    inputs_b: int
    outputs_a: int
    outputs_b: int

    def ops(self, party: int) -> List[tuple]:
        """Collins–Gisin projectors: the last outcome of each input is dropped."""
        if party == ALICE:
            return [(ALICE, x, a) for x in range(self.inputs_a) for a in range(self.outputs_a - 1)]
        return [(BOB, y, b) for y in range(self.inputs_b) for b in range(self.outputs_b - 1)]

    @property
    def n_cg(self) -> int:
        """Length of a Collins–Gisin coefficient vector (constant term included)."""
        ka = self.inputs_a * (self.outputs_a - 1)
        kb = self.inputs_b * (self.outputs_b - 1)
        return 1 + ka + kb + ka * kb


CHSH_SCENARIO = Scenario(2, 2, 2, 2)
I3322_SCENARIO = Scenario(3, 3, 2, 2)
CGLMP3_SCENARIO = Scenario(2, 2, 3, 3)


def normalize_level(level) -> str:
    """Canonical level string. Accepted: an integer k (all products of up to k
    operators), or '+'-separated terms mixing integers and party patterns, e.g.
    '1+AB', '2', '1+AB+AAB+ABB', '3'. Pattern terms are words of A/B letters, each
    letter one projector of that party (AAB = A_x A_x' B_y)."""
    s = str(level).replace(" ", "").upper()
    terms = s.split("+")
    if not s or not all(t.isdigit() or (t and set(t) <= {"A", "B"}) for t in terms):
        raise ValueError(f"unsupported NPA level {level!r}; e.g. 1, 1+AB, 2, 1+AB+AAB+ABB, 3")
    return s


def _pattern_words(sc: Scenario, pattern: str) -> List[Word]:
    from itertools import product as iproduct
    pools = [[(op,) for op in sc.ops(ALICE if c == "A" else BOB)] for c in pattern]
    return [sum(choice, ()) for choice in iproduct(*pools)]


def generating_words(sc: Scenario, level) -> List[Word]:
    """Reduced, nonzero, distinct operator words indexing the moment matrix.

    Order: identity, then words by increasing length and, within a length, words that
    mix both parties before one-party words (stable). So 1, 1+AB, 2, 3, ... are nested
    as leading principal submatrices: level 2 of 3322 is [1 | A B | AB | AA' BB']."""
    from itertools import product as iproduct
    level = normalize_level(level)
    ops = [(op,) for op in sc.ops(ALICE) + sc.ops(BOB)]
    cands: List[Word] = [()]
    for t in level.split("+"):
        if t.isdigit():
            for k in range(1, int(t) + 1):
                cands += [sum(c, ()) for c in iproduct(ops, repeat=k)]
        else:
            cands += _pattern_words(sc, t)
    out, seen = [], set()
    one_party = lambda w: len({op[0] for op in w}) < 2 if len(w) > 1 else False
    for w in sorted(cands, key=lambda w: (len(w), one_party(w))):  # stable
        r = reduce_word(w)
        if r is None or r in seen:
            continue
        seen.add(r)
        out.append(r)
    return out
