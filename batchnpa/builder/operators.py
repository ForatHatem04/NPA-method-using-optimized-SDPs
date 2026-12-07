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
    s = str(level).replace(" ", "").upper()
    if s not in LEVELS:
        raise ValueError(f"unsupported NPA level {level!r}; choose one of {LEVELS}")
    return s


def generating_words(sc: Scenario, level) -> List[Word]:
    """Reduced, nonzero, distinct operator words indexing the moment matrix."""
    level = normalize_level(level)
    A = [(op,) for op in sc.ops(ALICE)]
    B = [(op,) for op in sc.ops(BOB)]
    cands: List[Word] = [()] + A + B
    if level in ("1+AB", "2"):
        cands += [a + b for a in A for b in B]
    if level == "2":
        cands += [a1 + a2 for a1 in A for a2 in A]
        cands += [b1 + b2 for b1 in B for b2 in B]
    out, seen = [], set()
    for w in cands:
        r = reduce_word(w)
        if r is None or r in seen:
            continue
        seen.add(r)
        out.append(r)
    return out
