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
static inline v4d bcd(double a) { return (v4d){a, a, a, a}; }
static inline v8f bcs(float a) { return (v8f){a, a, a, a, a, a, a, a}; }
static inline double hsumd(v4d a) { return a[0] + a[1] + a[2] + a[3]; }
static inline float hsums(v8f a) { return a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7]; }
enum { FULL, LOWER, UPPER };               /* shape of a left factor */
#define MIN(p, q) ((p) < (q) ? (p) : (q))
#define NMAT 19
#define NVEC 12

typedef struct {
    int n, G, maxn, maxm, max_iter, patience, correctors;
    const int32_t *cls, *order;
    const uint8_t *fixed, *mask;
    const double *fixed_vals, *start, *w, *target;
    double tol, single_gap;
    dpotrf_t dpotrf;
    spotrf_t spotrf;
    double *y, *Y, *gap;
    int32_t *iters, *iters32;
    uint8_t *status;
    atomic_int next;
    int B;
} job_t;

typedef struct {               /* one instance: structure of S x S, scaled data, current state */
    int n, m, iters;
    int *rows, *grp, *ptr, *pi, *pj, *first;
    double *F0, *w, *y, *Z, *cnt, gap;
} inst_t;

#define AT(A, i) (*(VEC *)((A) + (i)))
#define LDR(n) (((n) + VL - 1) & ~(VL - 1))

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
#include "ipm_kernel.h"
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
#include "ipm_kernel.h"
#undef VL
#define VL 8                    /* workspaces are sized for the larger padding */

typedef struct {
    double *mat, *M, *vec, *inst;
    int *ibuf;
} work_t;

static int one(job_t *J, work_t *W, int b) {
    const int N = J->n;
    inst_t I;
    int *col = W->ibuf + N, *ent;
    I.rows = W->ibuf; I.grp = col + J->G; I.ptr = I.grp + J->G; I.pi = I.ptr + J->G + 1; I.pj = I.pi + N * N;
    ent = I.pj + N * N;
    int *fill = ent + N * N, *c = fill + J->G;
    I.first = c + N * N;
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

    /* start: X_0 from the shared point, Z_0 = t X_0^-1 - C with t = 1.3 lambda_max(L^T C L) */
    {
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
        status = iterate_s(J, &I, (float *)W->mat, (float *)W->M, (float *)W->vec, ent, J->single_gap, tg,
                           J->max_iter, 2);
        J->iters32[b] = I.iters;
        if (status != 2) {
            if (!(I.gap < 1)) {                                   /* no progress: start over in FP64 */
                memcpy(I.y, ys, sizeof(double) * m);
                memcpy(I.Z, Zs, sizeof(double) * n * n);
            }
            for (int i = 0; i < n; i++) for (int j = 0; j < i; j++)
                I.Z[i * n + j] = I.Z[j * n + i] = 0.5 * (I.Z[i * n + j] + I.Z[j * n + i]);
            status = iterate_d(J, &I, W->mat, W->M, W->vec, ent, J->tol, target, J->max_iter, J->patience);
            if (!(I.gap < 1e-4) && status == 1) {                 /* the FP32 state was unusable */
                memcpy(I.y, ys, sizeof(double) * m);
                memcpy(I.Z, Zs, sizeof(double) * n * n);
                status = iterate_d(J, &I, W->mat, W->M, W->vec, ent, J->tol, target, J->max_iter, J->patience);
            }
        }
    } else
        status = iterate_d(J, &I, W->mat, W->M, W->vec, ent, J->tol, target, J->max_iter, J->patience);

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
    W.ibuf = malloc(sizeof(int) * (N + 5 * G + 4 * N * N + 8));
    if (bad || !W.ibuf) return (void *)1;
    memset(W.mat, 0, sizeof(double) * sm);
    memset(W.vec, 0, sizeof(double) * sv);
    memset(W.M, 0, sizeof(double) * sM);
    for (;;) {
        int b = atomic_fetch_add(&J->next, 1);
        if (b >= J->B) break;
        J->status[b] = (uint8_t)one(J, &W, b);
    }
    free(W.mat); free(W.vec); free(W.M); free(W.inst); free(W.ibuf);
    return NULL;
}

/* status: 0 converged, 1 best iterate, 2 target proven, 3 not solved (bad input).
 * order: a permutation of the rows, any one gives the same answer (see solvers.ipm_native.row_order).
 * y must be pre-filled (moments that are not variables keep their value), Y with zeros.
 * single_gap <= 0: FP64 only. iters counts both precisions, iters32 the FP32 part. */
int npa_ipm_batch(int B, int n, int G, const int32_t *cls, const int32_t *order, const uint8_t *fixed,
                  const double *fixed_vals, const double *start, const uint8_t *mask, const double *w, const double *target, double tol,
                  double single_gap, int max_iter, int patience, int correctors, int threads, void *dpotrf,
                  void *spotrf, double *y, double *Y, int32_t *iters, int32_t *iters32, double *gap,
                  uint8_t *status) {
    int m = 0;
    for (int g = 0; g < G; g++) m += !fixed[g];
    job_t J = {.n = n, .G = G, .maxn = n, .maxm = m, .max_iter = max_iter, .patience = patience,
               .correctors = correctors, .cls = cls, .order = order, .fixed = fixed, .mask = mask, .fixed_vals = fixed_vals,
               .start = start, .w = w, .target = target, .tol = tol, .single_gap = single_gap,
               .dpotrf = (dpotrf_t)dpotrf, .spotrf = (spotrf_t)spotrf, .y = y, .Y = Y, .gap = gap,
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
