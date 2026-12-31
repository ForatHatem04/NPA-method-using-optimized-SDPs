/* Precision-templated part of ipm.c: dense kernels and the interior-point iteration.
 * Included twice, with REAL = double and REAL = float. Expects REAL, VEC (32-byte vector of REAL),
 * VL (its length), FN(name), SQRT, FABS, HUGE_PIVOT, PIVOT_TOL, BIG, TINY and POTRF(J).
 * Matrices are row-major with leading dimension LDR(n); the padding columns are zero. */


/* ---------------------------------------------------------------- dense kernels
 * Matrices are row-major with leading dimension LDR(n); the padding columns are zero. */

/* C[i,:] += sum_{p in [lo,hi)} A[i,p] B[p,:] over columns [0, w) */
static inline void FN(row_axpys)(int lo, int hi, int w, const REAL *a, const REAL *B, int ld, REAL *c) {
    int p = lo;
    for (; p + 4 <= hi; p += 4) {
        const REAL *b0 = B + (size_t)p * ld, *b1 = b0 + ld, *b2 = b1 + ld, *b3 = b2 + ld;
        VEC a0 = bc(a[p]), a1 = bc(a[p + 1]), a2 = bc(a[p + 2]), a3 = bc(a[p + 3]);
        for (int j = 0; j < w; j += VL)
            AT(c, j) += a0 * AT(b0, j) + a1 * AT(b1, j) + a2 * AT(b2, j) + a3 * AT(b3, j);
    }
    for (; p < hi; p++) {
        const REAL *b0 = B + (size_t)p * ld;
        VEC a0 = bc(a[p]);
        for (int j = 0; j < w; j += VL) AT(c, j) += a0 * AT(b0, j);
    }
}
/* C = A B, four rows by two vectors at a time with the sums kept in registers */
static void FN(mm)(int n, int shape, const REAL *A, const REAL *B, REAL *C) {
    const int ld = LDR(n);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const REAL *a0 = A + i * ld, *a1 = a0 + ld, *a2 = a1 + ld, *a3 = a2 + ld;
        const int lo = shape == UPPER ? i : 0, hi = shape == LOWER ? i + 4 : n;
        for (int j = 0; j < ld; j += 2 * VL) {
            const int two = j + VL < ld;
            VEC s0 = bc(0), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
            if (two)
                for (int p = lo; p < hi; p++) {
                    const VEC x = AT(B + p * ld, j), y = AT(B + p * ld, j + VL);
                    const VEC c0 = bc(a0[p]), c1 = bc(a1[p]), c2 = bc(a2[p]), c3 = bc(a3[p]);
                    s0 += c0 * x; s1 += c1 * x; s2 += c2 * x; s3 += c3 * x;
                    t0 += c0 * y; t1 += c1 * y; t2 += c2 * y; t3 += c3 * y;
                }
            else
                for (int p = lo; p < hi; p++) {
                    const VEC x = AT(B + p * ld, j);
                    s0 += bc(a0[p]) * x; s1 += bc(a1[p]) * x; s2 += bc(a2[p]) * x; s3 += bc(a3[p]) * x;
                }
            REAL *c = C + i * ld + j;
            AT(c, 0) = s0; AT(c, ld) = s1; AT(c, 2 * ld) = s2; AT(c, 3 * ld) = s3;
            if (two) { AT(c, VL) = t0; AT(c, ld + VL) = t1; AT(c, 2 * ld + VL) = t2; AT(c, 3 * ld + VL) = t3; }
        }
    }
    for (; i < n; i++) {
        memset(C + i * ld, 0, sizeof(REAL) * ld);
        FN(row_axpys)(shape == UPPER ? i : 0, shape == LOWER ? i + 1 : n, ld, A + i * ld, B, ld, C + i * ld);
    }
}
/* T[i,j] = sum_e Xi[p_e, i] Z[q_e, j] for i, j >= r (j from the vector boundary below r on):
 * the part of X^-1 F_l Z that the Schur matrix reads, with (p_e, q_e) the entries of group l;
 * ep and eq hold p_e and q_e times the leading dimension. */
static void FN(schur_block)(int n, int r, int ne, const int *ep, const int *eq, const REAL *Xi, const REAL *Z, REAL *T) {
    const int ld = LDR(n), j0 = r & ~(VL - 1);
    int i = r;
    for (; i + 4 <= n; i += 4)
        for (int j = j0; j < ld; j += 2 * VL) {
            const int two = j + VL < ld;
            VEC s0 = bc(0), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
            for (int e = 0; e < ne; e++) {
                const REAL *x = Xi + ep[e] + i, *z = Z + eq[e] + j;
                const VEC c0 = bc(x[0]), c1 = bc(x[1]), c2 = bc(x[2]), c3 = bc(x[3]), u = AT(z, 0);
                s0 += c0 * u; s1 += c1 * u; s2 += c2 * u; s3 += c3 * u;
                if (two) { const VEC v = AT(z, VL); t0 += c0 * v; t1 += c1 * v; t2 += c2 * v; t3 += c3 * v; }
            }
            REAL *c = T + i * ld + j;
            AT(c, 0) = s0; AT(c, ld) = s1; AT(c, 2 * ld) = s2; AT(c, 3 * ld) = s3;
            if (two) { AT(c, VL) = t0; AT(c, ld + VL) = t1; AT(c, 2 * ld + VL) = t2; AT(c, 3 * ld + VL) = t3; }
        }
    for (; i < n; i++)
        for (int j = j0; j < ld; j += VL) {
            VEC s0 = bc(0);
            for (int e = 0; e < ne; e++) s0 += bc(Xi[ep[e] + i]) * AT(Z + eq[e], j);
            AT(T + i * ld, j) = s0;
        }
}
static void FN(transpose)(int n, const REAL *A, REAL *B) {
    int ld = LDR(n);
    memset(B, 0, sizeof(REAL) * n * ld);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) B[j * ld + i] = A[i * ld + j];
}
static void FN(symmetrize)(int n, REAL *A) {
    int ld = LDR(n);
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) {
        REAL t = 0.5 * (A[i * ld + j] + A[j * ld + i]);
        A[i * ld + j] = A[j * ld + i] = t;
    }
}
static REAL FN(inner)(int n, const REAL *A, const REAL *B) {
    VEC s = bc(0);
    for (int i = 0; i < n * LDR(n); i += VL) s += AT(A, i) * AT(B, i);
    return hsum(s);
}

/* Lower Cholesky factor in place, left-looking, four columns at a time. A pivot below
 * tiny * (original diagonal) is replaced by a huge one, which zeroes that unknown in the
 * solves (the usual treatment of a numerically singular Schur matrix). With strict != 0 the
 * routine fails instead (used to test positive definiteness). */
static int FN(chol)(int m, int ld, REAL *A, int strict) {
    for (int j = 0; j < m; j += 4) {
        int jb = m - j < 4 ? m - j : 4;
        REAL *Lj[4];
        for (int q = 0; q < jb; q++) Lj[q] = A + (size_t)(j + q) * ld;
        REAL d0[4];
        for (int q = 0; q < jb; q++) d0[q] = Lj[q][j + q];
        for (int i = j; i < m; i += 2) {
            int two = i + 1 < m;
            REAL *r0 = A + (size_t)i * ld, *r1 = two ? r0 + ld : r0;
            VEC s[8];
            for (int q = 0; q < 8; q++) s[q] = bc(0);
            if (jb == 4) {
                VEC s0 = bc(0), s1 = bc(0), s2 = bc(0), s3 = bc(0), t0 = bc(0), t1 = bc(0), t2 = bc(0), t3 = bc(0);
                const REAL *l0 = Lj[0], *l1 = Lj[1], *l2 = Lj[2], *l3 = Lj[3];
                for (int p = 0; p + VL <= j; p += VL) {
                    VEC x = AT(r0, p), y = AT(r1, p), a = AT(l0, p), b = AT(l1, p), c = AT(l2, p), d = AT(l3, p);
                    s0 += x * a; s1 += x * b; s2 += x * c; s3 += x * d;
                    t0 += y * a; t1 += y * b; t2 += y * c; t3 += y * d;
                }
                s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3; s[4] = t0; s[5] = t1; s[6] = t2; s[7] = t3;
            } else
                for (int q = 0; q < jb; q++) for (int p = 0; p + VL <= j; p += VL) {
                    s[q] += AT(r0, p) * AT(Lj[q], p);
                    s[q + 4] += AT(r1, p) * AT(Lj[q], p);
                }
            for (int u = 0; u <= two; u++) {
                REAL *r = u ? r1 : r0;
                int row = i + u;
                for (int q = 0; q < jb && j + q <= row; q++) {
                    REAL v = r[j + q] - hsum(s[q + 4 * u]);
                    for (int z = j & ~(VL - 1); z < j; z++) v -= r[z] * Lj[q][z];      /* tail of the dot product */
                    for (int z = 0; z < q; z++) v -= r[j + z] * Lj[q][j + z];
                    if (row == j + q) {
                        if (strict) { if (!(v > 0)) return 1; }
                        else if (!(v > PIVOT_TOL * d0[q])) v = HUGE_PIVOT;
                        r[j + q] = SQRT(v);
                    } else r[j + q] = v / Lj[q][j + q];
                }
            }
        }
    }
    return 0;
}
/* Li = L^-1 (lower), rows computed top down */
static void FN(inv_lower)(int n, const REAL *L, REAL *Li) {
    int ld = LDR(n);
    memset(Li, 0, sizeof(REAL) * n * ld);
    for (int i = 0; i < n; i++) {
        REAL *r = Li + i * ld, d = 1.0 / L[i * ld + i];
        FN(row_axpys)(0, i, LDR(i ? i : 1), L + i * ld, Li, ld, r);
        for (int j = 0; j < i; j++) r[j] *= -d;
        r[i] = d;
    }
}
static void FN(chol_solve)(int m, int ld, const REAL *L, REAL *x) {
    for (int i = 0; i < m; i++) {
        const REAL *r = L + (size_t)i * ld;
        REAL s = 0;
        VEC t = bc(0);
        int p = 0;
        for (; p + VL <= i; p += VL) t += AT(r, p) * AT(x, p);
        for (; p < i; p++) s += r[p] * x[p];
        x[i] = (x[i] - s - hsum(t)) / r[i];
    }
    for (int i = m - 1; i >= 0; i--) {
        const REAL *r = L + (size_t)i * ld;
        REAL a = x[i] /= r[i];
        VEC av = bc(a);
        int p = 0;
        for (; p + VL <= i; p += VL) AT(x, p) -= av * AT(r, p);
        for (; p < i; p++) x[p] -= a * r[p];
    }
}
/* the same with L^T stored in the upper triangle (what LAPACK leaves in our row-major array) */
static void FN(chol_solve_upper)(int m, int ld, const REAL *U, REAL *x) {
    for (int i = 0; i < m; i++) {
        const REAL *r = U + (size_t)i * ld;
        const REAL a = x[i] /= r[i];
        const VEC av = bc(a);
        int p = i + 1;
        for (; p < m && (p & (VL - 1)); p++) x[p] -= a * r[p];
        for (; p + VL <= m; p += VL) AT(x, p) -= av * AT(r, p);
        for (; p < m; p++) x[p] -= a * r[p];
    }
    for (int i = m - 1; i >= 0; i--) {
        const REAL *r = U + (size_t)i * ld;
        REAL s = 0;
        VEC t = bc(0), u = bc(0);
        int p = i + 1;
        for (; p < m && (p & (VL - 1)); p++) s += r[p] * x[p];
        for (; p + 2 * VL <= m; p += 2 * VL) { t += AT(r, p) * AT(x, p); u += AT(r, p + VL) * AT(x, p + VL); }
        for (; p + VL <= m; p += VL) t += AT(r, p) * AT(x, p);
        for (; p < m; p++) s += r[p] * x[p];
        x[i] = (x[i] - s - hsum(t) - hsum(u)) / r[i];
    }
}
/* Smallest eigenvalue of the tridiagonal matrix (d, e), known to lie in [lo, hi]: multisection on Sturm
 * counts. Returns the lower end of the last bracket, STEP_TOL (relative) wide: a step length from it is
 * at most that much too short and never too long. v: scratch. */
static REAL FN(sturm_min)(int n, const REAL *d, const REAL *e, REAL *v, REAL lo, REAL hi) {
    /* e2[i]: squared off-diagonals, never 0, so that no quotient below is 0 / 0 */
    REAL *e2 = v;
    for (int i = 0; i + 1 < n; i++) e2[i] = e[i] * e[i] + TINY;
    VEC grid;
    for (int i = 0; i < VL; i++) grid[i] = i + 1;
    for (int it = 0; it < 24 && hi - lo > (REAL)STEP_TOL * (FABS(lo) + FABS(hi)) + TINY; it++) {
        /* 8 points inside (lo, hi) at once: the negative pivots of S - x tell on which side of the
         * smallest eigenvalue x lies. Divisions wait for each other along i only, not across points. */
        const REAL w = (hi - lo) / 9;
        VEC x[8 / VL], q[8 / VL];
        __typeof__(x[0] < x[0]) neg[8 / VL];                      /* -1 where a pivot was negative */
        for (int u = 0; u < 8 / VL; u++) {
            x[u] = bc(lo) + bc(w) * (grid + bc((REAL)(u * VL)));
            q[u] = bc(d[0]) - x[u];
            neg[u] = q[u] < bc(0);
        }
        for (int i = 1; i < n; i++) for (int u = 0; u < 8 / VL; u++) {
            q[u] = bc(d[i]) - x[u] - bc(e2[i - 1]) / q[u];
            neg[u] |= q[u] < bc(0);
        }
        int below = 0;                                            /* points proven to lie below */
        while (below < 8 && !neg[below / VL][below % VL]) below++;
        if (below < 8) hi = x[below / VL][below % VL];
        if (below) lo = x[(below - 1) / VL][(below - 1) % VL];
        else if (!(w > 0)) break;
    }
    return lo;
}
/* Smallest eigenvalue of symmetric S (destroyed): Householder tridiagonalization, then
 * sturm_min on the result, which stays in d and e. */
static REAL FN(lam_min)(int n, REAL *S, REAL *v, REAL *p, REAL *d, REAL *e) {
    int ld = LDR(n);
    for (int k = 0; k + 2 < n; k++) {
        REAL *row = S + k * ld, nrm = 0;
        for (int j = k + 1; j < n; j++) nrm += row[j] * row[j];
        nrm = SQRT(nrm);
        if (nrm == 0) { e[k] = 0; continue; }
        REAL alpha = row[k + 1] > 0 ? -nrm : nrm, h = nrm * nrm - row[k + 1] * alpha;
        memset(v, 0, sizeof(REAL) * ld);
        for (int j = k + 1; j < n; j++) v[j] = row[j];
        v[k + 1] -= alpha;
        REAL K = 0;
        int j0 = (k + 1) & ~(VL - 1);
        for (int i = k + 1; i < n; i++) {
            VEC s = bc(0);
            for (int j = j0; j < ld; j += VL) s += AT(S + i * ld, j) * AT(v, j);
            p[i] = hsum(s) / h;
            K += v[i] * p[i];
        }
        K /= 2 * h;
        for (int j = 0; j <= k; j++) p[j] = 0;
        for (int j = n; j < ld; j++) p[j] = 0;
        for (int j = k + 1; j < n; j++) p[j] -= K * v[j];
        for (int i = k + 1; i < n; i++) {
            VEC a = bc(v[i]), b = bc(p[i]);
            for (int j = j0; j < ld; j += VL) AT(S + i * ld, j) -= a * AT(p, j) + b * AT(v, j);
        }
        e[k] = alpha;
    }
    if (n > 1) e[n - 2] = S[(n - 2) * ld + n - 1];
    REAL lo = BIG, hi = BIG;
    for (int i = 0; i < n; i++) {
        d[i] = S[i * ld + i];
        REAL r = (i ? FABS(e[i - 1]) : 0) + (i + 1 < n ? FABS(e[i]) : 0);
        if (d[i] - r < lo) lo = d[i] - r;
        if (d[i] < hi) hi = d[i];
    }
    return FN(sturm_min)(n, d, e, v, lo, hi);
}


/* Runs the method from the state (I->y, I->Z) and leaves the best iterate there.
 * Returns 0: gap <= tol, 1: stopped (best iterate), 2: the dual value proves ``target``. */
#ifndef MATRIX
/* out_k = <F_k, A>;  A = sum_k v_k F_k */
#define TOTAL(A, out) for (int k = 0; k < m; k++) { REAL s_ = 0; for (int e_ = ptr[k]; e_ < ptr[k + 1]; e_++) s_ += (A)[ent[e_]]; (out)[k] = s_; }
#define MATRIX(v, A) do { memset(A, 0, sizeof(REAL) * sz); for (int k = 0; k < m; k++) for (int e_ = ptr[k]; e_ < ptr[k + 1]; e_++) (A)[ent[e_]] = (v)[k]; } while (0)
#endif
static int FN(iterate)(const job_t *J, inst_t *I, REAL *mat, REAL *M, REAL *vec, int *ent, double tol,
                       double target, int max_iter, int patience) {
    const int n = I->n, m = I->m, ld = LDR(n), sz = n * ld;
    const int *ptr = I->ptr;
    REAL *mats[NMAT], *vecs[NVEC];
    for (int i = 0; i < NMAT; i++) mats[i] = mat + (size_t)i * J->maxn * LDR(J->maxn);
    for (int i = 0; i < NVEC; i++) vecs[i] = vec + (size_t)i * LDR(J->maxm > J->maxn ? J->maxm : J->maxn);
    REAL *X = mats[0], *Z = mats[1], *Lx = mats[2], *Lz = mats[3], *Lxi = mats[4], *Lzi = mats[5], *Xi = mats[6],
         *dX = mats[7], *dZ = mats[8], *H = mats[9], *XdX = mats[10], *T = mats[11], *S = mats[12],
         *LxiT = mats[13], *LziT = mats[14], *bZ = mats[15], *dX2 = mats[16], *dZ2 = mats[17], *F0 = mats[18];
    REAL *w = vecs[0], *y = vecs[1], *dy = vecs[2], *a = vecs[3], *by = vecs[4], *r = vecs[5], *t1 = vecs[6],
         *t2 = vecs[7], *t3 = vecs[8], *t4 = vecs[9], *dy2 = vecs[10], *h = vecs[11];
    for (int e = 0; e < ptr[m]; e++) {
        ent[e] = I->pi[e] * ld + I->pj[e];
        I->ep[e] = I->pi[e] * ld; I->eq[e] = I->pj[e] * ld;
    }
    memset(F0, 0, sizeof(REAL) * sz);
    memset(Z, 0, sizeof(REAL) * sz);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        F0[i * ld + j] = (REAL)I->F0[i * n + j];
        Z[i * ld + j] = (REAL)I->Z[i * n + j];
    }
    for (int k = 0; k < m; k++) { w[k] = (REAL)I->w[k]; y[k] = (REAL)I->y[k]; }
    double bg = INFINITY;
    int bi = 0, it, status = 1;
    memcpy(by, y, sizeof(REAL) * m);
    memcpy(bZ, Z, sizeof(REAL) * sz);
    const int mld = LDR(m);
    for (it = 0; it <= max_iter; it++) {
        MATRIX(y, X);
        for (int i = 0; i < sz; i++) X[i] += F0[i];
        TOTAL(Z, r);
        const double XZ = FN(inner)(n, X, Z);
        double rd = 0, obj = 0;
        for (int k = 0; k < m; k++) { rd += fabs(w[k] + r[k]); obj += w[k] * y[k]; }
        const double g = (fabs(XZ) + rd) / (1 + fabs(obj));
        if (!isfinite(g)) break;
        if (g < bg) { bg = g; bi = it; memcpy(by, y, sizeof(REAL) * m); memcpy(bZ, Z, sizeof(REAL) * sz); }
        /* dual value <F0, Z> plus what the residual adds (|y_k| <= 1): a bound if Z >= 0 */
        if (FN(inner)(n, F0, Z) + rd <= target) {
            bg = g; bi = it; memcpy(by, y, sizeof(REAL) * m); memcpy(bZ, Z, sizeof(REAL) * sz);
            status = 2; break;
        }
        if (bg <= tol) { status = 0; break; }
        if (it == max_iter || it - bi >= patience) break;
        memcpy(Lx, X, sizeof(REAL) * sz);
        memcpy(Lz, Z, sizeof(REAL) * sz);
        if (FN(chol)(n, ld, Lx, 1) || FN(chol)(n, ld, Lz, 1)) break;
        FN(inv_lower)(n, Lx, Lxi); FN(inv_lower)(n, Lz, Lzi);
        FN(transpose)(n, Lxi, LxiT); FN(transpose)(n, Lzi, LziT);
        FN(mm)(n, UPPER, LxiT, Lxi, Xi);
        /* Schur matrix, lower triangle: row k, column l <= k */
        for (int l = 0; l < m; l++) {
            /* Groups are numbered by their first row, and F_l is symmetric: every group k >= l lies
             * inside rows and columns >= first row of l, and only that part of T is computed. */
            FN(schur_block)(n, I->first[l], ptr[l + 1] - ptr[l], I->ep + ptr[l], I->eq + ptr[l], Xi, Z, T);
            REAL *Ml = M + (size_t)l * mld;               /* row l holds column l of the lower part */
            for (int k = l; k < m; k++) {
                REAL s = 0;
                for (int e = ptr[k]; e < ptr[k + 1]; e++) s += T[ent[e]];
                Ml[k] = s;
            }
        }
        const int upper = POTRF(J) && m > 200;
        if (upper) {
            /* LAPACK (column-major): upper part of our rows = lower triangle of its columns */
            char uplo = 'L';
            int info = 0, mm_ = m, ll = mld;
            POTRF(J)(&uplo, &mm_, M, &ll, &info);
            if (info) break;
        } else {
            for (int k = 0; k < m; k++) for (int l = 0; l < k; l++) M[(size_t)k * mld + l] = M[(size_t)l * mld + k];
            FN(chol)(m, mld, M, 0);
        }
        TOTAL(Xi, a);
        const double mu = XZ / n;
#undef STEP
#undef SOLVE
#define SOLVE(x) do { if (upper) FN(chol_solve_upper)(m, mld, M, x); else FN(chol_solve)(m, mld, M, x); } while (0)
#define STEP(Li, LiT, D) ({ FN(mm)(n, LOWER, Li, D, S); FN(mm)(n, FULL, S, LiT, T); FN(symmetrize)(n, T); \
        double l_ = FN(lam_min)(n, T, t1, t2, t3, t4); l_ < 0 ? -1.0 / l_ : 1e30; })
        /* predictor */
        memcpy(dy, w, sizeof(REAL) * m);
        SOLVE(dy);
        MATRIX(dy, dX);
        FN(mm)(n, FULL, Xi, dX, XdX);
        FN(mm)(n, FULL, XdX, Z, dZ);
        FN(symmetrize)(n, dZ);
        for (int i = 0; i < sz; i++) dZ[i] = -Z[i] - dZ[i];
        double ap = MIN(1.0, STEP(Lxi, LxiT, dX)), ad = MIN(1.0, STEP(Lzi, LziT, dZ));
        double aff = (XZ + ap * FN(inner)(n, dX, Z) + ad * FN(inner)(n, X, dZ) + ap * ad * FN(inner)(n, dX, dZ)) / n;
        double q = MIN(ap, ad), pw = 3 * q * q > 1 ? 3 * q * q : 1;
        double sg = pow(aff > 0 ? aff / mu : 0, pw);
        sg = sg < 1e-6 ? 1e-6 : sg > 1 ? 1 : sg;
        const REAL sm = (REAL)(sg * mu);
        /* corrector, optionally repeated with the second-order term of the new direction */
        double P = 0, D = 0;
        for (int rep = 0; rep <= J->correctors; rep++) {
            const REAL *X1 = rep ? dX2 : dX, *Z1 = rep ? dZ2 : dZ;
            (void)X1;
            FN(mm)(n, FULL, XdX, Z1, H);
            FN(symmetrize)(n, H);
            TOTAL(H, h);
            REAL *yy = rep ? r : dy2;
            for (int k = 0; k < m; k++) yy[k] = w[k] + sm * a[k] - h[k];
            SOLVE(yy);
            REAL *Xn = rep ? dX : dX2, *Zn = rep ? dZ : dZ2;
            MATRIX(yy, Xn);
            FN(mm)(n, FULL, Xi, Xn, XdX);
            FN(mm)(n, FULL, XdX, Z, Zn);
            FN(symmetrize)(n, Zn);
            for (int i = 0; i < sz; i++) Zn[i] = sm * Xi[i] - Z[i] - Zn[i] - H[i];
            double p1 = STEP(Lxi, LxiT, Xn), d1 = STEP(Lzi, LziT, Zn);
            if (rep == 0) {
                P = p1; D = d1;
                if (MIN(1.0, 0.95 * P) * MIN(1.0, 0.95 * D) > 0.8) break;      /* already long */
            } else {
                if (MIN(1.0, p1) * MIN(1.0, d1) > 1.02 * MIN(1.0, P) * MIN(1.0, D)) {
                    P = p1; D = d1;
                    memcpy(dy2, r, sizeof(REAL) * m);
                    memcpy(dX2, dX, sizeof(REAL) * sz);
                    memcpy(dZ2, dZ, sizeof(REAL) * sz);
                }
                break;
            }
        }
        const double f = 0.9 + 0.09 * q;
        P = MIN(1.0, f * P); D = MIN(1.0, f * D);
        for (int k = 0; k < m; k++) y[k] += (REAL)P * dy2[k];
        for (int i = 0; i < sz; i++) Z[i] += (REAL)D * dZ2[i];
        FN(symmetrize)(n, Z);
    }
    for (int k = 0; k < m; k++) I->y[k] = by[k];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) I->Z[i * n + j] = bZ[i * ld + j];
    I->gap = bg;
    I->iters += it;
    return status;
}
