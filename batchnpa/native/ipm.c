/* Batched interior-point method in moment form: native kernel of solvers/ipm_native.py.
 *
 * Mathematics: solvers/ipm.py (HKM direction, Mehrotra predictor-corrector, SDPT3 step rule).
 * Differences that matter for speed:
 *   - one instance per thread, taken from a shared counter (no batch padding, no shared BLAS);
 *   - the Schur matrix M_kl = sum_{(i,j) in k} (X^-1 F_l Z)_ij is formed from the sparsity of
 *     the F_l: every entry (p,q) of group l is one rank-one update X^-1[:,p] Z[q,:], so all
 *     groups together cost n^4 multiply-adds instead of the m^2 n^2 of M = V V^T. M is symmetric,
 *     so later groups need only a trailing block of each product; ``order`` (a row order chosen
 *     once per structure) makes those blocks small and leaves 0.6 to 0.7 n^4;
 *   - the start is primal and dual strictly feasible: y = analytic center of the shared
 *     feasible set, Z = t X_c^-1 - C. <F_k, X_c^-1> = 0 there, so <F_k, Z> = -w_k exactly;
 *   - an instance may stop as soon as its dual value proves a target;
 *   - mixed precision: the iteration runs in FP32 until the relative gap is below ``single_gap``
 *     (or a target is proven with a margin), then continues in FP64 from that state.
 * Nothing here is trusted: the caller certifies y and Y with verified FP64 arithmetic.
 */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef double v4d __attribute__((vector_size(32), aligned(8), may_alias));
typedef float v8f __attribute__((vector_size(32), aligned(4), may_alias));
typedef void (*dpotrf_t)(char *, int *, double *, int *, int *);
typedef void (*spotrf_t)(char *, int *, float *, int *, int *);
typedef void (*ssyevd_t)(char *, char *, int *, float *, int *, float *, float *, int *, int *, int *, int *);
typedef void (*dsyevd_t)(char *, char *, int *, double *, int *, double *, double *, int *, int *, int *, int *);
static inline v4d bcd(double a) { return (v4d){a, a, a, a}; }
static inline v8f bcs(float a) { return (v8f){a, a, a, a, a, a, a, a}; }
static inline double hsumd(v4d a) { return a[0] + a[1] + a[2] + a[3]; }
static inline float hsums(v8f a) { return a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7]; }
enum { FULL, LOWER, UPPER };               /* shape of a left factor */
#define MIN(p, q) ((p) < (q) ? (p) : (q))
#define STEP_TOL 1e-3                      /* relative accuracy of the step lengths */
#define NMAT 19
#define NVEC 12

typedef struct {
    int n, G, maxn, maxm, max_iter, patience, correctors;
    const int32_t *cls, *order;
    const uint8_t *fixed, *mask;
    const double *fixed_vals, *start, *w, *target, *y0, *Z0, *hinv;
    const int32_t *hgrp;
    double tol, single_gap;
    dpotrf_t dpotrf;
    spotrf_t spotrf;
    dsyevd_t dsyevd;             /* not NULL: Nesterov-Todd direction in FP64; ssyevd: in FP32 */
    ssyevd_t ssyevd;
    double *y, *Y, *gap;
    int32_t *iters, *iters32;
    uint8_t *status;
    atomic_int next;
    int B;
} job_t;

typedef struct {               /* one instance: structure of S x S, scaled data, current state */
    int n, m, iters;
    int *rows, *grp, *ptr, *pi, *pj, *first, *uptr, *ep, *eq;
    double *F0, *w, *y, *Z, *cnt, gap;
} inst_t;

#define AT(A, i) (*(VEC *)((A) + (i)))
#define LDR(n) (((n) + VL - 1) & ~(VL - 1))
#define LDR8(n) (((n) + 7) & ~7)

#define REAL double
#define VEC v4d
#define VL 4
#define FN(name) name##_d
#define bc bcd
#define hsum hsumd
#define SQRT sqrt
#define FABS fabs
#define HUGE_PIVOT 1e64
#define PIVOT_TOL 1e-15
#define BIG 1e300
#define TINY 1e-300
#define POTRF(J) (J)->dpotrf
#define SYEVD(J) (J)->dsyevd
#include "ipm_kernel.h"
#include "ipm_nt.h"
#undef REAL
#undef VEC
#undef VL
#undef FN
#undef bc
#undef hsum
#undef SQRT
#undef FABS
#undef HUGE_PIVOT
#undef PIVOT_TOL
#undef BIG
#undef TINY
#undef POTRF
#undef SYEVD
#define REAL float
#define VEC v8f
#define VL 8
#define FN(name) name##_s
#define bc bcs
#define hsum hsums
#define SQRT sqrtf
#define FABS fabsf
#define HUGE_PIVOT 1e30f
#define PIVOT_TOL 1e-7f
#define BIG 1e37f
#define TINY 1e-37f
#define POTRF(J) (J)->spotrf
#define SYEVD(J) (J)->ssyevd
#include "ipm_kernel.h"
#include "ipm_nt.h"
#undef VL
#define VL 8                    /* workspaces are sized for the larger padding */

typedef struct {
    double *mat, *M, *vec, *inst, *lwk;
    int *ibuf, *liw;
} work_t;

/* Third-order start on the central path. With X_c = L L^T the shared center and H = (<F_k, P F_l P>),
 * P = X_c^-1, its Hessian, the path at z = 1/t is X = L (1 + z A_1 + z^2 A_2 + z^3 A_3 + ...) L^T and
 * Z = t L^-T S L^-1 with S = (1 + z A_1 + ...)^-1 = 1 + z S_1 + ...:
 *     a_1 = H^-1 w,   a_k = H^-1 F*(L^-T R_k L^-1),   R_k = -sum_{0<j<k} S_j A_{k-j},
 *     A_k = L^-1 F(a_k) L^-T,   S_1 = -A_1,   S_k = R_k - A_k.
 * Every term of S but the first is orthogonal to all F_k, so the truncated pair is exactly feasible for
 * every z; only positivity limits z, and it is tested by Cholesky factorizations with a margin. The
 * largest z tried is ALPHA over the spectral norm of A_1. Returns 0 and fills I->y, I->Z, or 1. */
#define ALPHA 1.6
#define MARGIN 0.08
static void apply_sym(int m, const double *H, const double *x, double *y) {
    int k = 0;
    memset(y, 0, sizeof(double) * m);
    for (; k + 4 <= m; k += 4) {
        const double *h = H + (size_t)k * m;
        const v4d a = bcd(x[k]), b = bcd(x[k + 1]), c = bcd(x[k + 2]), d = bcd(x[k + 3]);
        int j = 0;
        for (; j + 4 <= m; j += 4)
            *(v4d *)(y + j) += a * *(const v4d *)(h + j) + b * *(const v4d *)(h + m + j)
                               + c * *(const v4d *)(h + 2 * m + j) + d * *(const v4d *)(h + 3 * m + j);
        for (; j < m; j++) y[j] += x[k] * h[j] + x[k + 1] * h[m + j] + x[k + 2] * h[2 * m + j] + x[k + 3] * h[3 * m + j];
    }
    for (; k < m; k++) for (int j = 0; j < m; j++) y[j] += x[k] * H[(size_t)k * m + j];
}
static int series_start(const job_t *J, inst_t *I, work_t *W, double **q, double *vec, int vl) {
    const int n = I->n, m = I->m, ld = (n + 3) & ~3, sz = n * ld;
    double *L = q[0], *Li = q[1], *LiT = q[2], *T = q[3], *V = q[4], *R = q[5], *A[4], *S[4], *a[4], *u = vec + 4 * vl;
    (void)W;
    for (int k = 1; k <= 3; k++) { A[k] = q[5 + k]; S[k] = q[8 + k]; a[k] = vec + (4 + k) * vl; }
    memset(L, 0, sizeof(double) * sz);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) L[i * ld + j] = I->F0[i * n + j];
    for (int k = 0; k < m; k++) for (int e = I->ptr[k]; e < I->ptr[k + 1]; e++) L[I->pi[e] * ld + I->pj[e]] = I->y[k];
    if (chol_d(n, ld, L, 1)) return 1;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < ld; j++) L[i * ld + j] = 0;
    inv_lower_d(n, L, Li);
    transpose_d(n, Li, LiT);
    memcpy(u, I->w, sizeof(double) * m);
    for (int k = 1; k <= 3; k++) {
        if (k == 2) mm_d(n, FULL, A[1], A[1], R);
        if (k == 3) {
            mm_d(n, FULL, A[1], A[2], R);
            mm_d(n, FULL, S[2], A[1], T);
            for (int i = 0; i < sz; i++) R[i] -= T[i];
        }
        if (k > 1) {
            symmetrize_d(n, R);
            mm_d(n, UPPER, LiT, R, V);
            mm_d(n, FULL, V, Li, T);
            for (int g = 0; g < m; g++) {
                double s = 0;
                for (int e = I->ptr[g]; e < I->ptr[g + 1]; e++) s += T[I->pi[e] * ld + I->pj[e]];
                u[g] = s;
            }
        }
        apply_sym(m, J->hinv, u, a[k]);
        memset(T, 0, sizeof(double) * sz);
        for (int g = 0; g < m; g++) for (int e = I->ptr[g]; e < I->ptr[g + 1]; e++) T[I->pi[e] * ld + I->pj[e]] = a[k][g];
        mm_d(n, LOWER, Li, T, V);
        mm_d(n, FULL, V, LiT, A[k]);
        symmetrize_d(n, A[k]);
        for (int i = 0; i < sz; i++) S[k][i] = k == 1 ? -A[1][i] : R[i] - A[k][i];
    }
    memcpy(T, A[1], sizeof(double) * sz);
    const double lo = lam_min_d(n, T, vec, vec + vl, vec + 2 * vl, vec + 3 * vl);
    memcpy(T, S[1], sizeof(double) * sz);
    const double hi = -lam_min_d(n, T, vec, vec + vl, vec + 2 * vl, vec + 3 * vl);
    const double nrm = fabs(lo) > fabs(hi) ? fabs(lo) : fabs(hi);
    if (!(nrm > 1e-12) || !isfinite(nrm)) return 1;
    double z = ALPHA / nrm;
    for (int rep = 0; rep < 8; rep++, z /= 1.25) {
        const double z2 = z * z, z3 = z2 * z;
        for (int i = 0; i < sz; i++) V[i] = z * A[1][i] + z2 * A[2][i] + z3 * A[3][i];
        for (int i = 0; i < n; i++) V[i * ld + i] += 1 - MARGIN;
        if (chol_d(n, ld, V, 1)) continue;
        for (int i = 0; i < sz; i++) R[i] = z * S[1][i] + z2 * S[2][i] + z3 * S[3][i];
        for (int i = 0; i < n; i++) R[i * ld + i] += 1;
        memcpy(V, R, sizeof(double) * sz);
        for (int i = 0; i < n; i++) V[i * ld + i] -= MARGIN;
        if (chol_d(n, ld, V, 1)) continue;
        for (int g = 0; g < m; g++) I->y[g] += z * a[1][g] + z2 * a[2][g] + z3 * a[3][g];
        mm_d(n, UPPER, LiT, R, V);
        mm_d(n, FULL, V, Li, T);
        symmetrize_d(n, T);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) I->Z[i * n + j] = T[i * ld + j] / z;
        return 0;
    }
    return 1;
}

/* the FP64 iteration with the direction the job asks for */
static int iterate_64(const job_t *J, inst_t *I, work_t *W, int *ent, double target) {
    if (J->dsyevd) {
        const int s = iterate_nt_d(J, I, W->mat, W->M, W->vec, ent, W->lwk, W->liw, J->tol, target, J->max_iter, J->patience);
        if (s != 1 || I->gap < 1e-6) return s;                   /* else the scaling broke down: finish with HKM */
    }
    return iterate_d(J, I, W->mat, W->M, W->vec, ent, J->tol, target, J->max_iter, J->patience);
}

static int one(job_t *J, work_t *W, int b) {
    const int N = J->n;
    inst_t I;
    int *col = W->ibuf + N, *ent;
    I.rows = W->ibuf; I.grp = col + J->G; I.ptr = I.grp + J->G; I.pi = I.ptr + J->G + 1; I.pj = I.pi + N * N;
    ent = I.pj + N * N;
    int *fill = ent + 2 * N * N, *c = fill + J->G;
    I.first = c + N * N;
    I.uptr = I.first + J->G;
    I.ep = I.uptr + 2 * J->G + 1;
    I.eq = I.ep + N * N;
    I.F0 = W->inst; I.Z = I.F0 + N * N; I.w = I.Z + N * N; I.y = I.w + J->G; I.cnt = I.y + J->G;
    double *Zs = I.cnt + J->G, *ys = Zs + N * N;
    int n = 0, m = 0;
    for (int q = 0; q < N; q++) {
        const int i = J->order[q];
        if (!J->mask || J->mask[(size_t)b * N + i]) I.rows[n++] = i;
    }
    I.n = n; I.iters = 0;
    /* free groups of S x S, and their entries sorted by group (counting sort) */
    for (int g = 0; g < J->G; g++) col[g] = -1;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        int g = J->cls[I.rows[i] * N + I.rows[j]];
        I.F0[i * n + j] = J->fixed[g] ? J->fixed_vals[g] : 0;
        if (J->fixed[g]) { c[i * n + j] = -1; continue; }
        if (col[g] < 0) { col[g] = m; I.grp[m] = g; I.cnt[m] = 0; I.first[m] = i; m++; }
        c[i * n + j] = col[g];
        I.cnt[col[g]] += 1;
    }
    I.m = m;
    I.ptr[0] = 0;
    for (int k = 0; k < m; k++) { I.ptr[k + 1] = I.ptr[k] + (int)I.cnt[k]; fill[k] = I.ptr[k]; }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        int k = c[i * n + j];
        if (k >= 0) { I.pi[fill[k]] = i; I.pj[fill[k]++] = j; }
    }
    double scale = 0;
    const double *wg = J->w + (size_t)b * J->G;
    for (int k = 0; k < m; k++) { I.w[k] = wg[I.grp[k]]; if (!(fabs(I.w[k]) <= scale)) scale = fabs(I.w[k]); }
    if (!isfinite(scale)) return 3;
    if (scale == 0) scale = 1;
    for (int k = 0; k < m; k++) { I.w[k] /= scale; I.y[k] = J->start[I.grp[k]]; }
    const double target = J->target ? J->target[b] / scale : -INFINITY;

    int warm = J->y0 != NULL && J->Z0 != NULL;
    if (warm) {                                       /* the caller's strictly feasible pair, if it is one */
        const double *y0 = J->y0 + (size_t)b * J->G, *Z0 = J->Z0 + (size_t)b * N * N;
        for (int k = 0; k < m; k++) I.y[k] = y0[I.grp[k]];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++)
            I.Z[i * n + j] = Z0[(size_t)I.rows[i] * N + I.rows[j]] / scale;
        warm = isfinite(I.Z[0]);
        if (!warm) for (int k = 0; k < m; k++) I.y[k] = J->start[I.grp[k]];
    }
    if (!warm && J->hinv && n == N && !memcmp(I.grp, J->hgrp, sizeof(int32_t) * m)) {
        double *q[12];
        for (int i = 0; i < 12; i++) q[i] = W->mat + (size_t)i * J->maxn * LDR(J->maxn);
        warm = !series_start(J, &I, W, q, W->vec, LDR(J->maxm > J->maxn ? J->maxm : J->maxn));
    }
    /* start: X_0 from the shared point, Z_0 = t X_0^-1 - C with t = 1.3 lambda_max(L^T C L) */
    if (!warm) {
        const int ld = (n + 3) & ~3, sz = n * ld;
        double *X = W->mat, *q[8];
        for (int i = 0; i < 8; i++) q[i] = X + (size_t)i * J->maxn * ((J->maxn + 3) & ~3);
        double *L = q[0], *C = q[1], *S = q[2], *T = q[3], *H = q[4], *Li = q[5], *LiT = q[6], *Xi = q[7];
        memset(L, 0, sizeof(double) * sz);
        memset(C, 0, sizeof(double) * sz);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) L[i * ld + j] = I.F0[i * n + j];
        for (int k = 0; k < m; k++) for (int e = I.ptr[k]; e < I.ptr[k + 1]; e++) {
            L[I.pi[e] * ld + I.pj[e]] = I.y[k];
            C[I.pi[e] * ld + I.pj[e]] = I.w[k] / I.cnt[k];
        }
        if (chol_d(n, ld, L, 1)) return 3;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < ld; j++) L[i * ld + j] = 0;
        transpose_d(n, L, S);
        mm_d(n, FULL, C, L, T);
        mm_d(n, UPPER, S, T, H);
        symmetrize_d(n, H);
        double nh = 0;
        for (int i = 0; i < sz; i++) { nh += H[i] * H[i]; H[i] = -H[i]; }
        const int vl = ((J->maxm > J->maxn ? J->maxm : J->maxn) + 3) & ~3;
        double t = -1.3 * lam_min_d(n, H, W->vec, W->vec + vl, W->vec + 2 * vl, W->vec + 3 * vl);
        nh = sqrt(nh / n);
        if (!(t > 0.3 * nh)) t = 0.3 * nh + 1e-8;
        inv_lower_d(n, L, Li);
        transpose_d(n, Li, LiT);
        mm_d(n, UPPER, LiT, Li, Xi);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) I.Z[i * n + j] = t * Xi[i * ld + j] - C[i * ld + j];
    }

    int status = 1;
    J->iters32[b] = 0;
    if (J->single_gap > 0) {
        memcpy(ys, I.y, sizeof(double) * m);
        memcpy(Zs, I.Z, sizeof(double) * n * n);
        /* a target needs a margin in FP32: its rounding shows up in the certificate */
        const double tg = target - 2e-6 * (1 + fabs(target)) * n;
        status = J->ssyevd ? iterate_nt_s(J, &I, (float *)W->mat, (float *)W->M, (float *)W->vec, ent, (float *)W->lwk,
                                          W->liw, J->single_gap, tg, J->max_iter, 2)
                           : iterate_s(J, &I, (float *)W->mat, (float *)W->M, (float *)W->vec, ent, J->single_gap, tg,
                                       J->max_iter, 2);
        J->iters32[b] = I.iters;
        if (status != 2) {
            if (!(I.gap < 1)) {                                   /* no progress: start over in FP64 */
                memcpy(I.y, ys, sizeof(double) * m);
                memcpy(I.Z, Zs, sizeof(double) * n * n);
            }
            for (int i = 0; i < n; i++) for (int j = 0; j < i; j++)
                I.Z[i * n + j] = I.Z[j * n + i] = 0.5 * (I.Z[i * n + j] + I.Z[j * n + i]);
            status = iterate_64(J, &I, W, ent, target);
            if (!(I.gap < 1e-4) && status == 1) {                 /* the FP32 state was unusable */
                memcpy(I.y, ys, sizeof(double) * m);
                memcpy(I.Z, Zs, sizeof(double) * n * n);
                status = iterate_d(J, &I, W->mat, W->M, W->vec, ent, J->tol, target, J->max_iter, J->patience);
            }
        }
    } else
        status = iterate_64(J, &I, W, ent, target);

    double *yo = J->y + (size_t)b * J->G, *Yo = J->Y + (size_t)b * N * N;
    for (int k = 0; k < m; k++) yo[I.grp[k]] = I.y[k];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++)
        Yo[(size_t)I.rows[i] * N + I.rows[j]] = -scale * I.Z[i * n + j];
    J->gap[b] = I.gap;
    J->iters[b] = I.iters;
    return status;
}

static void *worker(void *arg) {
    job_t *J = arg;
    work_t W;
    const size_t N = J->n, G = J->G, vl = LDR(J->maxm > J->maxn ? J->maxm : J->maxn);
    const size_t sm = NMAT * N * LDR(J->maxn), sv = NVEC * vl, sM = (size_t)LDR(J->maxm) * (J->maxm + 1);
    int bad = posix_memalign((void **)&W.mat, 64, sizeof(double) * sm)
              | posix_memalign((void **)&W.vec, 64, sizeof(double) * sv)
              | posix_memalign((void **)&W.M, 64, sizeof(double) * sM)
              | posix_memalign((void **)&W.inst, 64, sizeof(double) * (3 * N * N + 4 * G + 8));
    W.ibuf = malloc(sizeof(int) * (N + 7 * G + 7 * N * N + 16));
    W.lwk = malloc(sizeof(double) * (1 + 6 * N + 2 * N * N));
    W.liw = malloc(sizeof(int) * (3 + 5 * N));
    if (bad || !W.ibuf || !W.lwk || !W.liw) return (void *)1;
    memset(W.mat, 0, sizeof(double) * sm);
    memset(W.vec, 0, sizeof(double) * sv);
    memset(W.M, 0, sizeof(double) * sM);
    for (;;) {
        int b = atomic_fetch_add(&J->next, 1);
        if (b >= J->B) break;
        J->status[b] = (uint8_t)one(J, &W, b);
    }
    free(W.mat); free(W.vec); free(W.M); free(W.inst); free(W.ibuf); free(W.lwk); free(W.liw);
    return NULL;
}

/* status: 0 converged, 1 best iterate, 2 target proven, 3 not solved (bad input).
 * order: a permutation of the rows, any one gives the same answer (see solvers.ipm_native.row_order).
 * y0, Z0: optional starting pair per instance (NULL: from the shared center; so is an instance whose
 * Z0 is not finite). hinv: optional inverse Hessian of -log det at ``start`` (m x m), its rows in the order
 * hgrp of the free groups; it switches on the third-order start for instances without a mask.
 * y must be pre-filled (moments that are not variables keep their value), Y with zeros.
 * single_gap <= 0: FP64 only. iters counts both precisions, iters32 the FP32 part. */
int npa_ipm_batch(int B, int n, int G, const int32_t *cls, const int32_t *order, const uint8_t *fixed,
                  const double *fixed_vals, const double *start, const uint8_t *mask, const double *w, const double *target,
                  const double *y0, const double *Z0, const double *hinv, const int32_t *hgrp, double tol,
                  double single_gap, int max_iter, int patience, int correctors, int threads, void *dpotrf,
                  void *spotrf, void *dsyevd, void *ssyevd, double *y, double *Y, int32_t *iters, int32_t *iters32, double *gap,
                  uint8_t *status) {
    int m = 0;
    for (int g = 0; g < G; g++) m += !fixed[g];
    job_t J = {.n = n, .G = G, .maxn = n, .maxm = m, .max_iter = max_iter, .patience = patience,
               .correctors = correctors, .cls = cls, .order = order, .fixed = fixed, .mask = mask, .fixed_vals = fixed_vals,
               .start = start, .w = w, .target = target, .y0 = y0, .Z0 = Z0, .hinv = hinv, .hgrp = hgrp, .tol = tol, .single_gap = single_gap,
               .dpotrf = (dpotrf_t)dpotrf, .spotrf = (spotrf_t)spotrf, .dsyevd = (dsyevd_t)dsyevd, .ssyevd = (ssyevd_t)ssyevd, .y = y, .Y = Y, .gap = gap,
               .iters = iters, .iters32 = iters32, .status = status, .B = B};
    atomic_init(&J.next, 0);
    if (threads > B) threads = B;
    if (threads < 1) threads = 1;
    pthread_t *th = malloc(sizeof(pthread_t) * threads);
    if (!th) return 1;
    int made = 0;
    for (int i = 1; i < threads; i++) if (!pthread_create(&th[made], NULL, worker, &J)) made++;
    void *own = worker(&J);
    for (int i = 0; i < made; i++) { void *r; pthread_join(th[i], &r); (void)r; }
    free(th);
    return own != NULL && made == 0;
}
