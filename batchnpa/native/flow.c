/* Closed-form dual certificates for 3322 objectives whose local bound is also their no-signalling
 * maximum: native kernel of screen/flow.py (mathematics there). Per objective: the best deterministic
 * vertex, a transport of the positive couplings by nine greedy steps, and an upper bound that is
 * proven by evaluating one linear identity with a rounding bound. No matrix, no iteration.
 * upper[b] = +inf where the transport does not exist. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

#define U 0x1p-53
#define BLOCK 1024
#define MIN(p, q) ((p) < (q) ? (p) : (q))
#define MAX(p, q) ((p) > (q) ? (p) : (q))

static double one(const double *g) {
    const double *u = g + 1, *v = g + 4, *C = g + 7;
    double best = -INFINITY;
    int bx = 0, by = 0;
    for (int s = 0; s < 8; s++) {                     /* Alice's outcomes; Bob's best answer is explicit */
        const int x0 = s & 1, x1 = s >> 1 & 1, x2 = s >> 2 & 1;
        double t = g[0] + x0 * u[0] + x1 * u[1] + x2 * u[2];
        int y = 0;
        for (int j = 0; j < 3; j++) {
            const double q = v[j] + x0 * C[j] + x1 * C[3 + j] + x2 * C[6 + j];
            if (q > 0) { t += q; y |= 1 << j; }
        }
        if (t > best) { best = t; bx = s; by = y; }
    }
    if (!isfinite(best)) return INFINITY;
    double x[3], y[3], s[3], t[3], a[3], b[3], c[3][3], h[3][3], f[3][3], r[3], d[3];
    for (int i = 0; i < 3; i++) {
        x[i] = bx >> i & 1; y[i] = by >> i & 1;
        s[i] = 1 - 2 * x[i]; t[i] = 1 - 2 * y[i];
    }
    for (int i = 0; i < 3; i++) {
        a[i] = -s[i] * (u[i] + C[3 * i] * y[0] + C[3 * i + 1] * y[1] + C[3 * i + 2] * y[2]);
        b[i] = -t[i] * (v[i] + C[i] * x[0] + C[3 + i] * x[1] + C[6 + i] * x[2]);
        for (int j = 0; j < 3; j++) { c[i][j] = s[i] * C[3 * i + j] * t[j]; h[i][j] = MAX(c[i][j], 0); }
    }
    for (int i = 0; i < 3; i++) r[i] = MAX(a[i], 0);
    for (int j = 0; j < 3; j++) d[j] = MAX(h[0][j] + h[1][j] + h[2][j] - MAX(b[j], 0), 0);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        const int k = (j + 1) % 3, l = (j + 2) % 3, p = (i + 1) % 3, q = (i + 2) % 3;
        double z = MIN(MIN(r[i], d[j]), h[i][j]);
        z = MIN(z, r[i] - d[k] + MIN(r[p], h[p][k]) + MIN(r[q], h[q][k]));
        z = MIN(z, r[i] - d[l] + MIN(r[p], h[p][l]) + MIN(r[q], h[q][l]));
        z = MIN(z, r[i] - d[k] - d[l] + MIN(r[p], h[p][k] + h[p][l]) + MIN(r[q], h[q][k] + h[q][l]));
        z = MAX(z, 0);
        f[i][j] = z; r[i] -= z; d[j] -= z; h[i][j] = 0;
    }
    /* weights of the 33 projectors, all >= 0 by construction; a failed transport leaves a residual */
    double A[3], B[3], e[3][3], F[3][3], G[3][3], sum = 0, q[16], cn = 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        F[i][j] = f[i][j]; G[i][j] = MAX(MAX(c[i][j], 0) - f[i][j], 0); e[i][j] = MAX(-c[i][j], 0);
    }
    for (int i = 0; i < 3; i++) {
        A[i] = MAX(a[i] - F[i][0] - F[i][1] - F[i][2], 0);
        B[i] = MAX(b[i] - G[0][i] - G[1][i] - G[2][i], 0);
    }
    /* q = c + sum of weight * (projector in the 16 monomials):  D = x + s P, E = y + t Q */
    for (int k = 0; k < 16; k++) { q[k] = g[k]; cn += fabs(g[k]); }
    for (int i = 0; i < 3; i++) {
        q[0] += A[i] * x[i] + B[i] * y[i];
        q[1 + i] += A[i] * s[i];
        q[4 + i] += B[i] * t[i];
        sum += A[i] + B[i];
        for (int j = 0; j < 3; j++) {
            /* e D E + F D (1 - E) + G (1 - D) E = F D + G E + (e - F - G) D E */
            const double w = e[i][j] - F[i][j] - G[i][j];
            q[0] += F[i][j] * x[i] + G[i][j] * y[j] + w * x[i] * y[j];
            q[1 + i] += F[i][j] * s[i] + w * s[i] * y[j];
            q[4 + j] += G[i][j] * t[j] + w * x[i] * t[j];
            q[7 + 3 * i + j] += w * s[i] * t[j];
            sum += e[i][j] + F[i][j] + G[i][j];
        }
    }
    double up = q[0];
    for (int k = 1; k < 16; k++) up += MAX(q[k], 0);
    /* Every q is a sum of at most 64 rounded terms and up of 16 more; the moduli of all terms add up to
     * at most cn + 8 sum (each weight enters at most 4 monomials, twice through w). */
    up += 4 * (128 * U) * (cn + 8 * sum);
    return isfinite(up) ? nextafter(up, INFINITY) : INFINITY;
}

typedef struct { long N; const double *cg; double *up; atomic_long next; } job_t;
static void *worker(void *arg) {
    job_t *J = arg;
    for (;;) {
        long s = atomic_fetch_add(&J->next, BLOCK);
        if (s >= J->N) return NULL;
        for (long i = s; i < MIN(J->N, s + BLOCK); i++) J->up[i] = one(J->cg + 16 * i);
    }
}
int npa_flow_3322(long N, const double *cg, int threads, double *up) {
    job_t J = {.N = N, .cg = cg, .up = up};
    atomic_init(&J.next, 0);
    if (threads > 1 + N / BLOCK) threads = (int)(1 + N / BLOCK);
    pthread_t th[64];
    if (threads > 64) threads = 64;
    int made = 0;
    for (int i = 1; i < threads; i++) if (!pthread_create(&th[made], NULL, worker, &J)) made++;
    worker(&J);
    for (int i = 0; i < made; i++) pthread_join(th[i], NULL);
    return 0;
}
