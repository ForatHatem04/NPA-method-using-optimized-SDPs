#!/usr/bin/env python3
"""Exact check of the efficiency limit for the Bell inequality I4322^2, where three events are compared in pairs. Standard library only.

    python proofs/verify_triangle.py

With an anchor A and a test A_ij for each pair i < j of Bob's three settings,

    sum_i P(A B_i) - sum_{i<j} [ P(not A_ij, B_i) + P(A_ij B_j) ]  <=  P(A)/eta .

THEOREM. States of Schmidt number at most two violate it if and only if eta > 3/7.

After the reduction of docs/detector_limits.md the three columns are (z_i, 1) and it remains to show that the three errors
add up to more than 2/3. The tests are the directions n_1, n_2, n_3 on the Bloch sphere, column i pays 1 + P_j - P_k, and
minimizing over z_i leaves (1 + n_j.n_k) / (2 a_i) with a_i = 1 + (Z_j - Z_k)/2, a_1 + a_2 + a_3 = 3. Checked here:
(1) this is more than 2/3 if |a_1 n_1 + a_2 n_2 + a_3 n_3|^2 > D; (2) that holds outside a small region of (l, a); (3) inside it
by Bernstein sign certificates. The proof follows an external work order; the boxes are found by this program.
"""
import sys
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polynomials import Invalid, Poly, least, need, nonnegative, variables  # noqa: E402


def reduction():
    # the cost of a column: K = 1 + (n_j - n_k).sigma/2 has determinant (1 + n_j.n_k)/2 and first entry a_i
    x = variables(*["%s%d" % (c, i) for i in (1, 2) for c in "XYZ"])
    d = [(x[i] - x[i + 3]) / 2 for i in range(3)]
    det = (1 + d[2]) * (1 - d[2]) - d[0] ** 2 - d[1] ** 2
    dot, n1, n2 = (sum((x[i + o] * x[i + q] for i in range(3)), 0) for o, q in ((0, 3), (0, 0), (3, 3)))
    need(4 * det == 4 - (n1 + n2 - 2 * dot), "the cost of a column")            # = 2 + 2 n_j.n_k for unit vectors
    # 2abc (errors - 2/3) * 2 = |M|^2 - D0 with D0 = 2(a^2+b^2+c^2) - 9 + 8abc/3
    a, b, u, v, w = variables("a", "b", "n2n3", "n3n1", "n1n2")
    c = 3 - a - b
    squares = a * a + b * b + c * c
    M2 = squares + 2 * (b * c * u + c * a * v + a * b * w)
    D0 = 2 * squares - 9 + Fr(8, 3) * a * b * c
    need(2 * ((1 + u) * b * c + (1 + v) * c * a + (1 + w) * a * b) - Fr(8, 3) * a * b * c == M2 - D0, "the sum of the errors")


def outside():
    """a <= b <= c = 1 + s, l = 2s - 1, k = ab."""
    s, k = variables("s", "k")
    l, c, e = 2 * s - 1, 1 + s, 2 - s                                         # a + b = e
    D = 2 * (e * e - 2 * k + c * c) - 9 + Fr(8, 3) * k * c
    need(D == l * l + Fr(4, 3) * l * k, "D")
    # s < 1/2: b <= c gives k >= (1-2s)(1+s), and l + 4k/3 >= (1-2s)(1+4s)/3 > 0, so D < 0
    need(l + Fr(4, 3) * (1 - 2 * s) * c == (1 - 2 * s) * (1 + 4 * s) / 3, "s < 1/2")
    X = e * e - 4 * k * s * s                                                  # |a n1 + b n2|^2 <= X
    T = c * c + X - D
    need(T == 2 * c * e - 4 * k * (s * s + l / 3), "T")
    need(T * T - 4 * c * c * X == Fr(16, 9) * k * c * c * (k * (3 * s - 1) ** 2 + 3 * (3 * s - 2) * l), "the large region")
    # what is left: 3s < 2 and k (3s-1)^2 <= 3 (2-3s) l, that is k (1+3l)^2 <= 6 l (1-3l), 0 < l < 1/3
    need(4 * (3 * s - 1) ** 2 == (1 + 3 * l) ** 2 and 2 * (2 - 3 * s) == 1 - 3 * l, "the region left")
    need((1 + 3 * l) ** 2 - 24 * l * (1 - 3 * l) == (9 * l - 1) ** 2, "ab <= 1/4")


L, a, q = variables("l", "a", "q")
b = (3 - L) / 2 - a


def inside():
    c = (3 + L) / 2
    C = c * c * (1 + q) * (2 - a * (1 + q))
    B = b * b * (1 - q) * (2 - a * (1 - q))
    H = L * (6 * q - Fr(2, 3) * L - Fr(4, 3) * a) - a * (1 - 3 * q) ** 2
    # heights: Z2 = -1 + 2u, Z1 = l + 2u, Z3 = 1 + 2u - 2a, u = a (1-q)/2; Mz = Z1 + Z2 + Z3; D - Mz^2 = a H
    u = a * (1 - q) / 2
    Z1, Z2, Z3 = L + 2 * u, 2 * u - 1, 1 + 2 * u - 2 * a
    Mz = a * Z1 + b * Z2 + c * Z3
    need(a + b + c == 3 and 2 * (a - 1) == Z2 - Z3 and 2 * (b - 1) == Z3 - Z1 and 2 * (c - 1) == Z1 - Z2, "the heights")
    need(Mz == Z1 + Z2 + Z3 and L * L + Fr(4, 3) * L * a * b - Mz * Mz == a * H, "the axial part")
    need(c * c * (1 - Z3 * Z3) == a * C and b * b * (1 - Z2 * Z2) == a * B, "the transverse parts")
    P = (C - B) ** 2 - 4 * (C + B) * (a + H)
    f = P.collect(2)
    need(len(f) == 5, "degree in q")
    box = [(0, Fr(1, 3)), (0, Fr(1, 4)), (0, 1)]
    need(least(f[2], box) > 0, "f2 > 0")
    boxes = nonnegative(-f[4], box) + nonnegative(f[3] + f[4], box)            # so f3 q^3 + f4 q^4 >= 0 on [0,1]
    R = 4 * f[0] * f[2] - f[1] ** 2                                            # > 0 makes f0 + f1 q + f2 q^2 > 0
    # near l = 0: a < 6l since b > 1; a = 6 l v
    W = R.at(L, 6 * L * a, q)
    need(all(k[0] >= 2 for k in W.c), "a factor l^2")
    W = Poly({(k[0] - 2, k[1], k[2]): v for k, v in W.c.items()}, 3)
    need(least(W, [(0, Fr(1, 100)), (0, 1), (0, 1)]) > 0, "small l")
    cells, x = 0, Fr(1, 100)
    while x < Fr(1, 3):
        y = min(x + Fr(1, 50), Fr(1, 3))
        while True:
            # the cutoff: h((3-l)/2 - h)(1+3l)^2 > 6l(1-3l) on [x,y] forces a < h, as a((3-l)/2 - a) grows up to a = 2/3
            h = next((Fr(k, 200) for k in range(1, 51) if least((h_ := Fr(k, 200)) * ((3 - L) / 2 - h_) * (1 + 3 * L) ** 2
                                                               - 6 * L * (1 - 3 * L), [(x, y), (0, 1), (0, 1)]) > 0), None)
            if h is not None and least(R, [(x, y), (0, h), (0, 1)]) > 0:
                break
            y = (x + y) / 2
            need(y - x > Fr(1, 10 ** 5), "no certificate near l = %s" % x)
        cells, x = cells + 1, y
    return boxes, cells


def attained():
    """Columns (-1/3, 1), (1/3, 1), (M, 1): errors at most 4/9 and (2M^2/9 + 2)/(1+M^2), so the value is 7/3 - 16/(9(1+M^2))."""
    M, = variables("M")
    need((3 - Fr(4, 9) - Fr(7, 3)) * 9 * (1 + M * M) - (2 * M * M + 18) == -16 * 1 + 0 * M, "the limit")
    dot = lambda x, y: (x[0] * y[0] + x[1] * y[1]) ** 2                         # tests: (1,1) accepts column 2, (M,1) accepts column 3
    first, second = (Fr(-1, 3), 1), (Fr(1, 3), 1)
    need(dot((1, 1), first) / 2 + dot((1, -1), second) / 2 == Fr(4, 9), "the first error")
    need(dot((M, 1 + 0 * M), first) + dot((M, 1 + 0 * M), second) == Fr(2, 9) * M * M + 2, "the two other errors")


def main():
    reduction(), outside()
    print("PASS (1), (2): the reduction, and the bound outside a small region")
    boxes, cells = inside()
    print("PASS (3): sign certificates, %d boxes and %d cells: the errors exceed 2/3, so no violation at eta <= 3/7" % (boxes, cells))
    attained()
    print("PASS (4): values 7/3 - 16/(9(1+M^2)) for every M: violated for every eta > 3/7")


if __name__ == "__main__":
    try:
        main()
    except Invalid as e:
        sys.exit("FAILED: %s" % e)
