"""Word reduction for two-party projective measurements.

An operator is a tuple ``(party, x, a)``: the projector for outcome ``a`` of
input ``x`` of ``party`` (0 = Alice, 1 = Bob).  A word is a tuple of operators.

Rules applied:
  * Alice and Bob operators commute, so a reduced word is Alice part + Bob part.
  * Projectors are idempotent:            P(a|x) P(a|x) = P(a|x).
  * Outcomes of one input are orthogonal: P(a|x) P(a'|x) = 0  for a != a'.

``reduce_word`` returns ``None`` for words equal to zero and ``()`` for the
identity.
"""
from __future__ import annotations

from typing import Optional, Tuple

Op = Tuple[int, int, int]
Word = Tuple[Op, ...]

ALICE, BOB = 0, 1


def _reduce_party(ops) -> Optional[list]:
    # Stack reduction: only the new operator and the top of the stack can
    # interact, and merging an idempotent projector creates no new neighbours.
    out: list = []
    for op in ops:
        if out and out[-1][1] == op[1]:  # same input
            if out[-1][2] == op[2]:
                continue  # P^2 = P
            return None  # orthogonal outcomes
        out.append(op)
    return out


def reduce_word(word: Word) -> Optional[Word]:
    a = _reduce_party(op for op in word if op[0] == ALICE)
    if a is None:
        return None
    b = _reduce_party(op for op in word if op[0] == BOB)
    if b is None:
        return None
    return tuple(a) + tuple(b)


def dagger(word: Word) -> Word:
    """Adjoint of a product of Hermitian projectors: reverse the order."""
    return tuple(reversed(word))


def canonical(word: Word) -> Word:
    """Representative of {w, w^dagger} for a reduced word.

    For real Bell coefficients the moment matrix can be taken real symmetric,
    which identifies <w> with <w^dagger> = conj(<w>).
    """
    a = tuple(op for op in word if op[0] == ALICE)
    b = tuple(op for op in word if op[0] == BOB)
    rev = a[::-1] + b[::-1]
    return min(word, rev)
