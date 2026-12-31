/* Batched interior-point method in moment form: native kernel of solvers/ipm_native.py.
 *
 * Mathematics: solvers/ipm.py (HKM direction, Mehrotra predictor-corrector, SDPT3 step rule).
 * Differences that matter for speed:
 *   - one instance per thread, taken from a shared counter (no batch padding, no shared BLAS);
 *   - the Schur matrix M_kl = sum_{(i,j) in k} (X^-1 F_l Z)_ij is formed from the sparsity of
 *     the F_l: every entry (p,q) of group l is one rank-one update X^-1[:,p] Z[q,:], so all
 *     groups together cost n^4 multiply-adds instead of the m^2 n^2 of M = V V^T;
 *   - the start is primal and dual strictly feasible: y = analytic center of the shared
 *     feasible set, Z = t X_c^-1 - C. <F_k, X_c^-1> = 0 there, so <F_k, Z> = -w_k exactly;
 *   - an instance may stop as soon as its dual value proves a target.
 * Nothing here is trusted: the caller certifies y and Y with verified arithmetic.
 */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef double v4 __attribute__((vector_size(32), aligned(8), may_alias));
typedef void (*potrf_t)(char *, int *, double *, int *, int *);
#define LD(n) (((n) + 3) & ~3)
#define AT(A, i) (*(v4 *)((A) + (i)))
static inline v4 bc(double a) { return (v4){a, a, a, a}; }
static inline double hsum(v4 a) { return a[0] + a[1] + a[2] + a[3]; }

/* ---------------------------------------------------------------- dense kernels
 * Matrices are row-major with leading dimension LD(n); the padding columns are zero. */

/* C[i,:] += sum_{p in [lo,hi)} A[i,p] B[p,:] over columns [0, w) */
static inline void row_axpys(int lo, int hi, int w, const double *a, const double *B, int ld, double *c) {
    int p = lo;
    for (; p + 4 <= hi; p += 4) {
        const double *b0 = B + (size_t)p * ld, *b1 = b0 + ld, *b2 = b1 + ld, *b3 = b2 + ld;
        v4 a0 = bc(a[p]), a1 = bc(a[p + 1]), a2 = bc(a[p + 2]), a3 = bc(a[p + 3]);
        for (int j = 0; j < w; j += 4)
            AT(c, j) += a0 * AT(b0, j) + a1 * AT(b1, j) + a2 * AT(b2, j) + a3 * AT(b3, j);
    }
    for (; p < hi; p++) {
        const double *b0 = B + (size_t)p * ld;
        v4 a0 = bc(a[p]);
        for (int j = 0; j < w; j += 4) AT(c, j) += a0 * AT(b0, j);
    }
}
enum { FULL, LOWER, UPPER };               /* shape of the left factor */
static void mm(int n, int shape, const double *A, const double *B, double *C) {
    int ld = LD(n);
    memset(C, 0, sizeof(double) * n * ld);
    for (int i = 0; i < n; i++)
        row_axpys(shape == UPPER ? i : 0, shape == LOWER ? i + 1 : n, ld, A + i * ld, B, ld, C + i * ld);
}
static void transpose(int n, const double *A, double *B) {
    int ld = LD(n);
    memset(B, 0, sizeof(double) * n * ld);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) B[j * ld + i] = A[i * ld + j];
}
static void symmetrize(int n, double *A) {
    int ld = LD(n);
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) {
        double t = 0.5 * (A[i * ld + j] + A[j * ld + i]);
        A[i * ld + j] = A[j * ld + i] = t;
    }
}
static double inner(int n, const double *A, const double *B) {
    v4 s = bc(0);
    for (int i = 0; i < n * LD(n); i += 4) s += AT(A, i) * AT(B, i);
    return hsum(s);
}

/* Lower Cholesky factor in place, left-looking, four columns at a time. A pivot below
 * tiny * (original diagonal) is replaced by a huge one, which zeroes that unknown in the
 * solves (the usual treatment of a numerically singular Schur matrix). With strict != 0 the
 * routine fails instead (used to test positive definiteness). */
static int chol(int m, int ld, double *A, int strict) {
    for (int j = 0; j < m; j += 4) {
        int jb = m - j < 4 ? m - j : 4;
        double *Lj[4];
        for (int q = 0; q < jb; q++) Lj[q] = A + (size_t)(j + q) * ld;
        double d0[4];
        for (int q = 0; q < jb; q++) d0[q] = Lj[q][j + q];
        for (int i = j; i < m; i += 2) {
            int two = i + 1 < m;
            double *r0 = A + (size_t)i * ld, *r1 = two ? r0 + ld : r0;
            v4 s[8];
            for (int q = 0; q < 8; q++) s[q] = bc(0);
            if (jb == 4) {
                v4 s0 = bc(0), s1 = bc(0), s2 = bc(0), s3 = bc(0), t0 = bc(0), t1 = bc(0), t2 = bc(0), t3 = bc(0);
                const double *l0 = Lj[0], *l1 = Lj[1], *l2 = Lj[2], *l3 = Lj[3];
                for (int p = 0; p < j; p += 4) {
                    v4 x = AT(r0, p), y = AT(r1, p), a = AT(l0, p), b = AT(l1, p), c = AT(l2, p), d = AT(l3, p);
                    s0 += x * a; s1 += x * b; s2 += x * c; s3 += x * d;
                    t0 += y * a; t1 += y * b; t2 += y * c; t3 += y * d;
                }
                s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3; s[4] = t0; s[5] = t1; s[6] = t2; s[7] = t3;
            } else
                for (int q = 0; q < jb; q++) for (int p = 0; p < j; p += 4) {
                    s[q] += AT(r0, p) * AT(Lj[q], p);
                    s[q + 4] += AT(r1, p) * AT(Lj[q], p);
                }
            for (int u = 0; u <= two; u++) {
                double *r = u ? r1 : r0;
                int row = i + u;
                for (int q = 0; q < jb && j + q <= row; q++) {
                    double v = r[j + q] - hsum(s[q + 4 * u]);
                    for (int z = 0; z < q; z++) v -= r[j + z] * Lj[q][j + z];
                    if (row == j + q) {
                        if (strict) { if (!(v > 0)) return 1; }
                        else if (!(v > 1e-15 * d0[q])) v = 1e64;
                        r[j + q] = sqrt(v);
                    } else r[j + q] = v / Lj[q][j + q];
                }
            }
        }
    }
    return 0;
}
/* Li = L^-1 (lower), rows computed top down */
static void inv_lower(int n, const double *L, double *Li) {
    int ld = LD(n);
    memset(Li, 0, sizeof(double) * n * ld);
    for (int i = 0; i < n; i++) {
        double *r = Li + i * ld, d = 1.0 / L[i * ld + i];
        row_axpys(0, i, LD(i ? i : 1), L + i * ld, Li, ld, r);
        for (int j = 0; j < i; j++) r[j] *= -d;
        r[i] = d;
    }
}
static void chol_solve(int m, int ld, const double *L, double *x) {
    for (int i = 0; i < m; i++) {
        const double *r = L + (size_t)i * ld;
        double s = 0;
        v4 t = bc(0);
        int p = 0;
        for (; p + 4 <= i; p += 4) t += AT(r, p) * AT(x, p);
        for (; p < i; p++) s += r[p] * x[p];
        x[i] = (x[i] - s - hsum(t)) / r[i];
    }
    for (int i = m - 1; i >= 0; i--) {
        const double *r = L + (size_t)i * ld;
        double a = x[i] /= r[i];
        v4 av = bc(a);
        int p = 0;
        for (; p + 4 <= i; p += 4) AT(x, p) -= av * AT(r, p);
        for (; p < i; p++) x[p] -= a * r[p];
    }
}
/* Smallest eigenvalue of symmetric S (destroyed): Householder tridiagonalization, then
 * bisection on Sturm counts to a relative accuracy of 1e-5, which is all a step length needs. */
static double lam_min(int n, double *S, double *v, double *p, double *d, double *e) {
    int ld = LD(n);
    for (int k = 0; k + 2 < n; k++) {
        double *row = S + k * ld, nrm = 0;
        for (int j = k + 1; j < n; j++) nrm += row[j] * row[j];
        nrm = sqrt(nrm);
        if (nrm == 0) { e[k] = 0; continue; }
        double alpha = row[k + 1] > 0 ? -nrm : nrm, h = nrm * nrm - row[k + 1] * alpha;
        memset(v, 0, sizeof(double) * ld);
        for (int j = k + 1; j < n; j++) v[j] = row[j];
        v[k + 1] -= alpha;
        double K = 0;
        int j0 = (k + 1) & ~3;
        for (int i = k + 1; i < n; i++) {
            v4 s = bc(0);
            for (int j = j0; j < ld; j += 4) s += AT(S + i * ld, j) * AT(v, j);
            p[i] = hsum(s) / h;
            K += v[i] * p[i];
        }
        K /= 2 * h;
        for (int j = 0; j <= k; j++) p[j] = 0;
        for (int j = n; j < ld; j++) p[j] = 0;
        for (int j = k + 1; j < n; j++) p[j] -= K * v[j];
        for (int i = k + 1; i < n; i++) {
            v4 a = bc(v[i]), b = bc(p[i]);
            for (int j = j0; j < ld; j += 4) AT(S + i * ld, j) -= a * AT(p, j) + b * AT(v, j);
        }
        e[k] = alpha;
    }
    if (n > 1) e[n - 2] = S[(n - 2) * ld + n - 1];
    double lo = 1e300, hi = 1e300;
    for (int i = 0; i < n; i++) {
        d[i] = S[i * ld + i];
        double r = (i ? fabs(e[i - 1]) : 0) + (i + 1 < n ? fabs(e[i]) : 0);
        if (d[i] - r < lo) lo = d[i] - r;
        if (d[i] < hi) hi = d[i];
    }
    for (int it = 0; it < 60 && hi - lo > 1e-5 * (fabs(lo) + fabs(hi)) + 1e-300; it++) {
        double x = 0.5 * (lo + hi), q = d[0] - x;
        int neg = q < 0;
        for (int i = 1; i < n && !neg; i++) {
            if (q == 0) q = 1e-300;
            q = d[i] - x - e[i - 1] * e[i - 1] / q;
            neg = q < 0;
        }
        if (neg) hi = x; else lo = x;
    }
    return lo;
}

/* ---------------------------------------------------------------- one instance */
typedef struct {
    int n, G, maxn, maxm, max_iter, patience, correctors;
    const int32_t *cls;
    const uint8_t *fixed, *mask;
    const double *fixed_vals, *start, *w, *target;
    double tol;
    potrf_t potrf;
    double *y, *Y, *gap;
    int32_t *iters;
    uint8_t *status;
    atomic_int next;
    int B;
} job_t;

typedef struct {
    double *mat, *M, *vec;
    int *ibuf;
} work_t;
#define NMAT 20
#define NVEC 16

static int one(job_t *J, work_t *W, int b) {
    const int N = J->n;
    int *rows = W->ibuf, *col = rows + N, *grp = col + J->G, *c = grp + J->G, *ptr = c + N * N,
        *ent = ptr + J->G + 1;
    int n = 0, m = 0;
    for (int i = 0; i < N; i++) if (!J->mask || J->mask[(size_t)b * N + i]) rows[n++] = i;
    const int ld = LD(n), sz = n * ld;
    double *X = W->mat, *mats[NMAT], *vecs[NVEC];
    for (int i = 0; i < NMAT; i++) mats[i] = X + (size_t)i * J->maxn * LD(J->maxn);
    for (int i = 0; i < NVEC; i++) vecs[i] = W->vec + (size_t)i * LD(J->maxm > J->maxn ? J->maxm : J->maxn);
    double *Z = mats[1], *Lx = mats[2], *Lz = mats[3], *Lxi = mats[4], *Lzi = mats[5], *Xi = mats[6],
           *dX = mats[7], *dZ = mats[8], *H = mats[9], *XdX = mats[10], *T = mats[11], *S = mats[12],
           *LxiT = mats[13], *LziT = mats[14], *bZ = mats[15], *C = mats[16], *dX2 = mats[17], *dZ2 = mats[18],
           *F0 = mats[19];
    double *w = vecs[0], *y = vecs[1], *dy = vecs[2], *a = vecs[3], *by = vecs[4], *r = vecs[5], *t1 = vecs[6],
           *t2 = vecs[7], *t3 = vecs[8], *t4 = vecs[9], *dy2 = vecs[10], *h = vecs[11], *cnt = vecs[12];
    /* free groups of S x S, and their entries sorted by group (counting sort) */
    for (int g = 0; g < J->G; g++) col[g] = -1;
    memset(F0, 0, sizeof(double) * sz);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        int g = J->cls[rows[i] * N + rows[j]];
        if (J->fixed[g]) { c[i * n + j] = -1; F0[i * ld + j] = J->fixed_vals[g]; continue; }
        if (col[g] < 0) { col[g] = m; grp[m] = g; cnt[m] = 0; m++; }
        c[i * n + j] = col[g];
        cnt[col[g]] += 1;
    }
    ptr[0] = 0;
    for (int k = 0; k < m; k++) ptr[k + 1] = ptr[k] + (int)cnt[k];
    for (int k = 0; k < m; k++) grp[k] = grp[k];
    int *fill = ent + n * n;
    for (int k = 0; k < m; k++) fill[k] = ptr[k];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        int k = c[i * n + j];
        if (k >= 0) ent[fill[k]++] = i * ld + j;
    }
    const int nent = ptr[m];
#define TOTAL(A, out) for (int k = 0; k < m; k++) { double s_ = 0; for (int e_ = ptr[k]; e_ < ptr[k + 1]; e_++) s_ += (A)[ent[e_]]; (out)[k] = s_; }
#define MATRIX(v, A) do { memset(A, 0, sizeof(double) * sz); for (int k = 0; k < m; k++) for (int e_ = ptr[k]; e_ < ptr[k + 1]; e_++) (A)[ent[e_]] = (v)[k]; } while (0)
    double scale = 0;
    const double *wg = J->w + (size_t)b * J->G;
    for (int k = 0; k < m; k++) { w[k] = wg[grp[k]]; if (fabs(w[k]) > scale) scale = fabs(w[k]); }
    if (!(scale > 0) || !isfinite(scale)) { if (!isfinite(scale)) return 3; scale = 1; }
    for (int k = 0; k < m; k++) { w[k] /= scale; y[k] = J->start[grp[k]]; }
    const double target = J->target ? J->target[b] / scale : -INFINITY;
    /* start: X_0 from the shared point, Z_0 = t X_0^-1 - C with t = 1.3 lambda_max(L^T C L) */
    MATRIX(y, X);
    for (int i = 0; i < sz; i++) X[i] += F0[i];
    memcpy(Lx, X, sizeof(double) * sz);
    if (chol(n, ld, Lx, 1)) return 3;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < ld; j++) Lx[i * ld + j] = 0;
    for (int k = 0; k < m; k++) t1[k] = w[k] / cnt[k];
    MATRIX(t1, C);
    transpose(n, Lx, S);
    mm(n, FULL, C, Lx, T);
    mm(n, UPPER, S, T, H);
    symmetrize(n, H);
    double nh = 0;
    for (int i = 0; i < sz; i++) { nh += H[i] * H[i]; H[i] = -H[i]; }
    double t = -1.3 * lam_min(n, H, t1, t2, t3, t4);
    nh = sqrt(nh / n);
    if (!(t > 0.3 * nh)) t = 0.3 * nh + 1e-8;
    inv_lower(n, Lx, Lxi);
    transpose(n, Lxi, LxiT);
    mm(n, UPPER, LxiT, Lxi, Xi);
    for (int i = 0; i < sz; i++) Z[i] = t * Xi[i] - C[i];
    symmetrize(n, Z);

    double bg = INFINITY;
    int bi = 0, it, status = 1;
    memcpy(by, y, sizeof(double) * m);
    memcpy(bZ, Z, sizeof(double) * sz);
    const int mld = LD(m);
    for (it = 0; it <= J->max_iter; it++) {
        MATRIX(y, X);
        for (int i = 0; i < sz; i++) X[i] += F0[i];
        TOTAL(Z, r);
        double XZ = inner(n, X, Z), rd = 0, obj = 0;
        for (int k = 0; k < m; k++) { rd += fabs(w[k] + r[k]); obj += w[k] * y[k]; }
        double g = (fabs(XZ) + rd) / (1 + fabs(obj));
        if (!isfinite(g)) break;
        if (g < bg) { bg = g; bi = it; memcpy(by, y, sizeof(double) * m); memcpy(bZ, Z, sizeof(double) * sz); }
        /* dual value <F0, Z> plus what the residual adds (|y_k| <= 1): a bound if Z >= 0 */
        if (inner(n, F0, Z) + rd <= target) {
            bg = g; bi = it; memcpy(by, y, sizeof(double) * m); memcpy(bZ, Z, sizeof(double) * sz);
            status = 2; break;
        }
        if (bg <= J->tol) { status = 0; break; }
        if (it == J->max_iter || it - bi >= J->patience) break;
        memcpy(Lx, X, sizeof(double) * sz);
        memcpy(Lz, Z, sizeof(double) * sz);
        if (chol(n, ld, Lx, 1) || chol(n, ld, Lz, 1)) break;
        inv_lower(n, Lx, Lxi); inv_lower(n, Lz, Lzi);
        transpose(n, Lxi, LxiT); transpose(n, Lzi, LziT);
        mm(n, UPPER, LxiT, Lxi, Xi);
        /* Schur matrix, lower triangle: row k, column l <= k */
        double *M = W->M;
        for (int l = 0; l < m; l++) {
            memset(T, 0, sizeof(double) * sz);
            int e0 = ptr[l], ne = ptr[l + 1] - e0, u = 0;
            for (; u + 4 <= ne; u += 4) {
                int q0 = ent[e0 + u], q1 = ent[e0 + u + 1], q2 = ent[e0 + u + 2], q3 = ent[e0 + u + 3];
                const double *z0 = Z + (q0 % ld) * ld, *z1 = Z + (q1 % ld) * ld, *z2 = Z + (q2 % ld) * ld, *z3 = Z + (q3 % ld) * ld;
                const double *x0 = Xi + (q0 / ld) * ld, *x1 = Xi + (q1 / ld) * ld, *x2 = Xi + (q2 / ld) * ld, *x3 = Xi + (q3 / ld) * ld;
                for (int i = 0; i < n; i++) {
                    v4 a0 = bc(x0[i]), a1 = bc(x1[i]), a2 = bc(x2[i]), a3 = bc(x3[i]);
                    double *ti = T + i * ld;
                    for (int j = 0; j < ld; j += 4)
                        AT(ti, j) += a0 * AT(z0, j) + a1 * AT(z1, j) + a2 * AT(z2, j) + a3 * AT(z3, j);
                }
            }
            for (; u < ne; u++) {
                int q0 = ent[e0 + u];
                const double *z0 = Z + (q0 % ld) * ld, *x0 = Xi + (q0 / ld) * ld;
                for (int i = 0; i < n; i++) {
                    v4 a0 = bc(x0[i]);
                    double *ti = T + i * ld;
                    for (int j = 0; j < ld; j += 4) AT(ti, j) += a0 * AT(z0, j);
                }
            }
            double *Ml = M + (size_t)l * mld;               /* row l holds column l of the lower part */
            for (int k = l; k < m; k++) {
                double s = 0;
                for (int e = ptr[k]; e < ptr[k + 1]; e++) s += T[ent[e]];
                Ml[k] = s;
            }
        }
        (void)nent;
        if (J->potrf && m > 200) {
            /* LAPACK (column-major): upper part of our rows = lower triangle of its columns */
            char uplo = 'L';
            int info = 0, mm_ = m, ll = mld;
            for (int k = 0; k < m; k++) t1[k] = M[(size_t)k * mld + k];
            J->potrf(&uplo, &mm_, M, &ll, &info);
            if (info) break;
            for (int k = 0; k < m; k++) for (int l = 0; l < k; l++) M[(size_t)k * mld + l] = M[(size_t)l * mld + k];
        } else {
            for (int k = 0; k < m; k++) for (int l = 0; l < k; l++) M[(size_t)k * mld + l] = M[(size_t)l * mld + k];
            chol(m, mld, M, 0);
        }
        TOTAL(Xi, a);
        const double mu = XZ / n;
#define STEP(Li, LiT, D) ({ mm(n, LOWER, Li, D, S); mm(n, FULL, S, LiT, T); symmetrize(n, T); \
        double l_ = lam_min(n, T, t1, t2, t3, t4); l_ < 0 ? -1.0 / l_ : 1e30; })
#define MIN(p, q) ((p) < (q) ? (p) : (q))
        /* predictor */
        memcpy(dy, w, sizeof(double) * m);
        chol_solve(m, mld, M, dy);
        MATRIX(dy, dX);
        mm(n, FULL, Xi, dX, XdX);
        mm(n, FULL, XdX, Z, dZ);
        symmetrize(n, dZ);
        for (int i = 0; i < sz; i++) dZ[i] = -Z[i] - dZ[i];
        double ap = MIN(1.0, STEP(Lxi, LxiT, dX)), ad = MIN(1.0, STEP(Lzi, LziT, dZ));
        double aff = (XZ + ap * inner(n, dX, Z) + ad * inner(n, X, dZ) + ap * ad * inner(n, dX, dZ)) / n;
        double q = MIN(ap, ad), pw = 3 * q * q > 1 ? 3 * q * q : 1;
        double sg = pow(aff > 0 ? aff / mu : 0, pw);
        sg = sg < 1e-6 ? 1e-6 : sg > 1 ? 1 : sg;
        const double sm = sg * mu;
        /* corrector, optionally repeated with the second-order term of the new direction */
        double P = 0, D = 0;
        for (int rep = 0; rep <= J->correctors; rep++) {
            const double *X1 = rep ? dX2 : dX, *Z1 = rep ? dZ2 : dZ;
            (void)X1;
            mm(n, FULL, XdX, Z1, H);
            symmetrize(n, H);
            TOTAL(H, h);
            double *yy = rep ? r : dy2;
            for (int k = 0; k < m; k++) yy[k] = w[k] + sm * a[k] - h[k];
            chol_solve(m, mld, M, yy);
            double *Xn = rep ? dX : dX2, *Zn = rep ? dZ : dZ2;
            MATRIX(yy, Xn);
            mm(n, FULL, Xi, Xn, XdX);
            mm(n, FULL, XdX, Z, Zn);
            symmetrize(n, Zn);
            for (int i = 0; i < sz; i++) Zn[i] = sm * Xi[i] - Z[i] - Zn[i] - H[i];
            double p1 = STEP(Lxi, LxiT, Xn), d1 = STEP(Lzi, LziT, Zn);
            if (rep == 0) {
                P = p1; D = d1;
                if (MIN(1.0, 0.95 * P) * MIN(1.0, 0.95 * D) > 0.8) break;      /* already long */
            } else {
                if (MIN(1.0, p1) * MIN(1.0, d1) > 1.02 * MIN(1.0, P) * MIN(1.0, D)) {
                    P = p1; D = d1;
                    memcpy(dy2, r, sizeof(double) * m);
                    memcpy(dX2, dX, sizeof(double) * sz);
                    memcpy(dZ2, dZ, sizeof(double) * sz);
                }
                break;
            }
        }
        const double f = 0.9 + 0.09 * q;
        P = MIN(1.0, f * P); D = MIN(1.0, f * D);
        for (int k = 0; k < m; k++) y[k] += P * dy2[k];
        for (int i = 0; i < sz; i++) Z[i] += D * dZ2[i];
        symmetrize(n, Z);
    }
    double *yo = J->y + (size_t)b * J->G, *Yo = J->Y + (size_t)b * N * N;
    for (int k = 0; k < m; k++) yo[grp[k]] = by[k];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++)
        Yo[(size_t)rows[i] * N + rows[j]] = -scale * bZ[i * ld + j];
    J->gap[b] = bg;
    J->iters[b] = bi;
    return status;
}

static void *worker(void *arg) {
    job_t *J = arg;
    work_t W;
    size_t nn = (size_t)J->maxn * LD(J->maxn), vl = LD(J->maxm > J->maxn ? J->maxm : J->maxn);
    size_t ib = (size_t)J->n + 4 * (size_t)J->G + 2 * (size_t)J->n * J->n + 8;
    int bad = posix_memalign((void **)&W.mat, 64, sizeof(double) * NMAT * nn)
              | posix_memalign((void **)&W.vec, 64, sizeof(double) * NVEC * vl)
              | posix_memalign((void **)&W.M, 64, sizeof(double) * (size_t)LD(J->maxm) * (J->maxm + 1));
    W.ibuf = malloc(sizeof(int) * ib);
    if (bad || !W.ibuf) return (void *)1;
    memset(W.mat, 0, sizeof(double) * NMAT * nn);
    memset(W.vec, 0, sizeof(double) * NVEC * vl);
    memset(W.M, 0, sizeof(double) * (size_t)LD(J->maxm) * (J->maxm + 1));
    for (;;) {
        int b = atomic_fetch_add(&J->next, 1);
        if (b >= J->B) break;
        J->status[b] = (uint8_t)one(J, &W, b);
    }
    free(W.mat); free(W.vec); free(W.M); free(W.ibuf);
    return NULL;
}

/* status: 0 converged, 1 best iterate, 2 target proven, 3 not solved (bad input).
 * y must be pre-filled (moments that are not variables keep their value), Y with zeros. */
int npa_ipm_batch(int B, int n, int G, const int32_t *cls, const uint8_t *fixed, const double *fixed_vals,
                  const double *start, const uint8_t *mask, const double *w, const double *target, double tol,
                  int max_iter, int patience, int correctors, int threads, void *potrf, double *y, double *Y,
                  int32_t *iters, double *gap, uint8_t *status) {
    int m = 0;
    for (int g = 0; g < G; g++) m += !fixed[g];
    job_t J = {.n = n, .G = G, .maxn = n, .maxm = m, .max_iter = max_iter, .patience = patience,
               .correctors = correctors, .cls = cls, .fixed = fixed, .mask = mask, .fixed_vals = fixed_vals,
               .start = start, .w = w, .target = target, .tol = tol, .potrf = (potrf_t)potrf, .y = y, .Y = Y,
               .gap = gap, .iters = iters, .status = status, .B = B};
    atomic_init(&J.next, 0);
    if (threads > B) threads = B;
    if (threads < 1) threads = 1;
    pthread_t *th = malloc(sizeof(pthread_t) * threads);
    if (!th) return 1;
    int made = 0;
    for (int i = 1; i < threads; i++) if (!pthread_create(&th[made], NULL, worker, &J)) made++;
    void *own = worker(&J);
    int bad = own != NULL;
    for (int i = 0; i < made; i++) { void *r; pthread_join(th[i], &r); (void)r; }
    free(th);
    return bad && made == 0;
}
