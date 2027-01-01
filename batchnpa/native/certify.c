/* Certified upper bounds from dual matrices, the common case of certify/bounds.py (the proof and the
 * rounding analysis are there and in certify/verified.py; names follow that code). For each instance:
 *   Y <- (Y0 + Y0^T)/2, shifted so that the free-group sums of C - Y vanish;  r = group sums of C - Y;
 *   if the floating-point Cholesky decomposition of -Y minus its error allowance runs to completion,
 *   lambda_max(Y) < 0 (Rump, BIT 46, 2006, Corollary 2.4 with mu = 0) and
 *   bound = offset + sum_fixed v r + sum_free |r| + rounding terms.
 * ok[b] = 0 and no bound where that test fails or the input is not finite: the caller decides those.
 * Compiled without value-changing optimizations; fused multiply-adds only reduce the rounding. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define U 0x1p-53
#define ETA 0x1p-1022
#define PHI (U * (1 + 2 * U))
typedef double v4d __attribute__((vector_size(32), aligned(8), may_alias));
static double gam(double k) { return k * U / (1 - k * U); }

typedef struct {
    int B, n, G;
    const int32_t *cls;
    const uint8_t *fixed;
    const double *cnt, *val, *C, *offset, *Y;
    double *bound;
    uint8_t *ok;
    atomic_int next;
} job_t;

/* 1 if the Cholesky decomposition of the lower triangle of A (row-major, n x ld) runs to completion */
static int completes(int n, int ld, double *A) {
    for (int i = 0; i < n; i++) {
        double *a = A + (size_t)i * ld;
        for (int j = 0; j <= i; j++) {
            const double *b = A + (size_t)j * ld;
            v4d s = {0, 0, 0, 0}, t = s;
            int p = 0;
            for (; p + 8 <= j; p += 8) { s += *(v4d *)(a + p) * *(v4d *)(b + p); t += *(v4d *)(a + p + 4) * *(v4d *)(b + p + 4); }
            for (; p + 4 <= j; p += 4) s += *(v4d *)(a + p) * *(v4d *)(b + p);
            double v = a[j];
            for (; p < j; p++) v -= a[p] * b[p];
            s += t;
            v -= s[0] + s[1] + s[2] + s[3];
            if (i == j) {
                if (!(v > 0) || !isfinite(v)) return 0;
                a[j] = sqrt(v);
            } else a[j] = v / b[j];
        }
    }
    return 1;
}

static int one(const job_t *J, int b, double *A, double *Y, double *g) {
    const int n = J->n, G = J->G, N = n * n, ld = (n + 3) & ~3;
    const double *C = J->C + (size_t)b * N, *Y0 = J->Y + (size_t)b * N;
    const int32_t *cls = J->cls;
    double *shift = g, *r = g + G, *ra = g + 2 * G, sumC = 0, probe = J->offset[b];
    memset(g, 0, sizeof(double) * 3 * G);
    for (int i = 0; i < N; i++) probe += fabs(Y0[i]) + fabs(C[i]);
    if (!isfinite(probe)) return 0;
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++)
        Y[i * n + j] = Y[j * n + i] = 0.5 * (Y0[i * n + j] + Y0[j * n + i]);
    for (int i = 0; i < N; i++) { r[cls[i]] += C[i]; ra[cls[i]] += Y[i]; }
    for (int k = 0; k < G; k++) { shift[k] = J->fixed[k] ? 0 : (r[k] - ra[k]) / J->cnt[k]; r[k] = ra[k] = 0; }
    for (int i = 0; i < N; i++) {
        Y[i] += shift[cls[i]];
        const double d = C[i] - Y[i];
        r[cls[i]] += d;
        ra[cls[i]] += fabs(d);
        sumC += fabs(C[i]);
    }
    double fix = 0, fabsum = 0, eq = 0, slack = 2 * U * sumC;
    for (int k = 0; k < G; k++) {
        if (J->fixed[k]) { fix += r[k] * J->val[k]; fabsum += fabs(r[k] * J->val[k]); }
        else eq += fabs(r[k]);
        slack += ra[k] * gam(J->cnt[k] + 3);
    }
    /* below(Y, 0): d_i = -y_ii exactly */
    const double gm = gam(n + 3);
    double tr = 0, dmax = 0;
    for (int i = 0; i < n; i++) {
        const double d = -Y[i * n + i], up = d + PHI * fabs(d);
        if (up > 0) tr += up;
        if (up > dmax) dmax = up;
    }
    tr *= 1 + 4 * n * U;
    const double M = 3 * (2 * n + dmax), c = gm / (1 - gm) * tr * (1 + 8 * U) + ceil(n * M * (1 + 8 * U)) * ETA;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) A[i * ld + j] = -Y[i * n + j];
        double d = -Y[i * n + i];
        d -= PHI * fabs(d);
        d -= c;
        d -= PHI * fabs(d);
        if (!(d > 0)) return 0;
        A[i * ld + i] = d;
    }
    if (!completes(n, ld, A)) return 0;
    const double total = J->offset[b] + fix + eq + slack, terms = fabs(J->offset[b]) + fabsum + eq + slack;
    J->bound[b] = nextafter(total + 2 * gam(G + 8) * terms, INFINITY);
    return 1;
}
static void *worker(void *arg) {
    job_t *J = arg;
    const size_t n = J->n, ld = (n + 3) & ~(size_t)3;
    double *A = calloc(n * ld + n * n + 3 * (size_t)J->G, sizeof(double));
    if (!A) return (void *)1;
    for (;;) {
        const int s = atomic_fetch_add(&J->next, 16);
        if (s >= J->B) break;
        for (int b = s; b < J->B && b < s + 16; b++) J->ok[b] = (uint8_t)one(J, b, A, A + n * ld, A + n * ld + n * n);
    }
    free(A);
    return NULL;
}
int npa_certify(int B, int n, int G, const int32_t *cls, const uint8_t *fixed, const double *cnt, const double *val,
                const double *C, const double *offset, const double *Y, int threads, double *bound, uint8_t *ok) {
    job_t J = {.B = B, .n = n, .G = G, .cls = cls, .fixed = fixed, .cnt = cnt, .val = val, .C = C, .offset = offset,
               .Y = Y, .bound = bound, .ok = ok};
    atomic_init(&J.next, 0);
    if (threads > 1 + B / 16) threads = 1 + B / 16;
    if (threads > 64) threads = 64;
    pthread_t th[64];
    int made = 0;
    for (int i = 1; i < threads; i++) if (!pthread_create(&th[made], NULL, worker, &J)) made++;
    void *own = worker(&J);                          /* ok starts as 0: a lost worker loses no proof */
    for (int i = 0; i < made; i++) pthread_join(th[i], NULL);
    return own != NULL;
}
