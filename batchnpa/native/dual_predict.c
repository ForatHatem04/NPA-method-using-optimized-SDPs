/* Proposals for dual certificates of "the quantum value is the local value": native kernel of
 * screen/dual_predict.py (mathematics, training and the NumPy reference are there). For each objective: its
 * 15 deviation coordinates, brought to a standard order by the symmetries of the problem; a few regression
 * models tried in turn, each giving the 63 free entries of a 15 x 15 matrix Z whose other entries follow from
 * the objective; the first Z that is positive definite is written as a 16 x 16 dual matrix.
 * Nothing here is trusted. ok[b] = 0 where no model succeeded. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

typedef float v4f __attribute__((vector_size(16), aligned(4), may_alias));
enum { NF = 804, NO = 64, NFREE = 63, NGROUP = 57, NPACK = 120 };
typedef struct {
    long N;
    int models, local, tries;           /* models 0..local-1 belong to the centers, the last one is global */
    const float *W;                     /* models x NF x NO */
    const double *centers;              /* local x 15 */
    const int32_t *free_, *pivot, *row, *col, *group, *code, *count;
    const double *T, *cg;               /* T: 64 x 15 x 16, rows D_i, E_j, D_i E_j for every deterministic point */
    double *Y;
    uint8_t *ok;
    atomic_long next;
} job_t;

static void order3(const double *a, int *p) {                        /* indices by decreasing value */
    p[0] = 0; p[1] = 1; p[2] = 2;
    for (int i = 1; i < 3; i++) for (int j = i; j > 0 && a[p[j]] > a[p[j - 1]]; j--) { int t = p[j]; p[j] = p[j - 1]; p[j - 1] = t; }
}
static int positive(double Z[15][15]) {
    double L[15][15];
    for (int i = 0; i < 15; i++) for (int j = 0; j <= i; j++) {
        double s = Z[i][j];
        for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        if (i == j) { if (!(s > 1e-10)) return 0; L[i][i] = sqrt(s); } else L[i][j] = s / L[j][j];
    }
    return 1;
}
static int one(const job_t *J, long b) {
    const double *g = J->cg + 16 * b, *C = g + 7;
    double best = -INFINITY;
    int bx = 0, by = 0;
    for (int s = 0; s < 8; s++) {
        double t = g[0];
        int y = 0;
        for (int i = 0; i < 3; i++) if (s >> i & 1) t += g[1 + i];
        for (int j = 0; j < 3; j++) {
            double q = g[4 + j];
            for (int i = 0; i < 3; i++) if (s >> i & 1) q += C[3 * i + j];
            if (q > 0) { t += q; y |= 1 << j; }
        }
        if (t > best) { best = t; bx = s; by = y; }
    }
    if (!isfinite(best)) return 0;
    double a[2][3], h[3][3];
    for (int i = 0; i < 3; i++) {
        const double s = bx >> i & 1 ? -1 : 1, t = by >> i & 1 ? -1 : 1;
        double u = g[1 + i], v = g[4 + i];
        for (int j = 0; j < 3; j++) {
            if (by >> j & 1) u += C[3 * i + j];
            if (bx >> j & 1) v += C[3 * j + i];
            h[i][j] = s * C[3 * i + j] * (by >> j & 1 ? -1 : 1);
        }
        a[0][i] = -s * u; a[1][i] = -t * v;
    }
    const double sa = a[0][0] + a[0][1] + a[0][2], sb = a[1][0] + a[1][1] + a[1][2], scale = sa + sb;
    if (!(scale > 1e-200) || !isfinite(scale)) return 0;
    /* standard order: the party with the larger sum first, each party by decreasing weight */
    const int swap = sa < sb;
    int p[3], q[3], perm[15];
    order3(a[swap], p); order3(a[!swap], q);
    double x[15], raw[15];
    for (int i = 0; i < 3; i++) {
        raw[i] = a[swap][p[i]]; raw[3 + i] = a[!swap][q[i]];
        perm[i] = swap ? 3 + p[i] : p[i]; perm[3 + i] = swap ? q[i] : 3 + q[i];
        for (int j = 0; j < 3; j++) {
            raw[6 + 3 * i + j] = swap ? -h[q[j]][p[i]] : -h[p[i]][q[j]];
            perm[6 + 3 * i + j] = swap ? 6 + 3 * q[j] + p[i] : 6 + 3 * p[i] + q[j];
        }
    }
    for (int i = 0; i < 15; i++) x[i] = raw[i] / scale;
    float f[NF], u[39];
    for (int i = 0; i < 15; i++) { u[i] = (float)x[i]; u[24 + i] = (float)(x[i] / sqrt(fabs(x[i]) + 0.01)); }
    for (int i = 0; i < 9; i++) u[15 + i] = fabsf(u[6 + i]);
    memcpy(f, u, sizeof(float) * 24);
    for (int i = 0, n = 24; i < 39; i++) for (int j = i; j < 39; j++) f[n++] = u[i] * u[j];
    /* models: the nearest center, the global one, then the next centers */
    int list[8], nl = 0;
    double d[64];
    for (int k = 0; k < J->local; k++) { d[k] = 0; for (int i = 0; i < 15; i++) { const double e = x[i] - J->centers[15 * k + i]; d[k] += e * e; } }
    while (nl < J->tries && nl < 8) {
        if (nl == 1) { list[nl++] = J->local; continue; }
        int m = -1;
        for (int k = 0; k < J->local; k++) if (d[k] < INFINITY && (m < 0 || d[k] < d[m])) m = k;
        if (m < 0) break;
        d[m] = INFINITY; list[nl++] = m;
    }
    for (int r = 0; r < nl; r++) {
        const float *W = J->W + (size_t)list[r] * NF * NO;
        v4f acc[NO / 4];
        memset(acc, 0, sizeof acc);
        for (int k = 0; k < NF; k++) {
            const v4f c = {f[k], f[k], f[k], f[k]};
            const v4f *w = (const v4f *)(W + (size_t)k * NO);
            for (int i = 0; i < NO / 4; i++) acc[i] += c * w[i];
        }
        const float *z = (const float *)acc;
        double e[NPACK], sum[NGROUP] = {0}, Z[15][15];
        for (int k = 0; k < 15; k++) sum[J->code[k]] = -x[k];               /* sum over the group must be x_k */
        for (int k = 0; k < NFREE; k++) {
            const int t = J->free_[k];
            e[t] = z[k];
            sum[J->group[t]] += (J->row[t] == J->col[t] ? 1 : 2) * e[t];
        }
        for (int k = 0; k < NGROUP; k++) { const int t = J->pivot[k]; e[t] = -sum[k] / (J->row[t] == J->col[t] ? 1 : 2); }
        for (int t = 0; t < NPACK; t++) Z[J->row[t]][J->col[t]] = Z[J->col[t]][J->row[t]] = e[t];
        if (!positive(Z)) continue;
        const double *T = J->T;
        int v = 0;                                                         /* deterministic_points: first outcome = 1, slowest first */
        for (int i = 0; i < 3; i++) v = 2 * v + !(bx >> i & 1);
        for (int i = 0; i < 3; i++) v = 2 * v + !(by >> i & 1);
        T += (size_t)v * 15 * 16;
        double ZT[15][16], *Y = J->Y + 256 * b;
        memset(ZT, 0, sizeof ZT);
        memset(Y, 0, 256 * sizeof(double));
        for (int i = 0; i < 15; i++) for (int j = 0; j < 15; j++) {
            const double *t = T + 16 * perm[j], s = scale * Z[i][j];
            for (int k = 0; k < 16; k++) ZT[i][k] += s * t[k];
        }
        for (int i = 0; i < 15; i++) {
            const double *t = T + 16 * perm[i];
            for (int j = 0; j < 16; j++) if (t[j] != 0) for (int k = 0; k < 16; k++) Y[16 * j + k] -= t[j] * ZT[i][k];
        }
        Y[0] -= 1e-8 * scale;                                              /* strictly negative definite, charged by the certificate */
        return 1;
    }
    return 0;
}
static void *worker(void *arg) {
    job_t *J = arg;
    for (;;) {
        const long s = atomic_fetch_add(&J->next, 64);
        if (s >= J->N) return NULL;
        for (long b = s; b < J->N && b < s + 64; b++) J->ok[b] = (uint8_t)one(J, b);
    }
}
int npa_dual_predict(long N, int models, int tries, const float *W, const double *centers, const int32_t *layout, const double *T,
                     const double *cg, int threads, double *Y, uint8_t *ok) {
    if (models < 1 || models > 65 || tries < 1) return 1;
    job_t J = {.N = N, .models = models, .local = models - 1, .tries = tries, .W = W, .centers = centers, .free_ = layout,
               .pivot = layout + NFREE, .row = layout + NFREE + NGROUP, .col = layout + NFREE + NGROUP + NPACK,
               .group = layout + NFREE + NGROUP + 2 * NPACK, .code = layout + NFREE + NGROUP + 3 * NPACK, .T = T, .cg = cg,
               .Y = Y, .ok = ok};
    atomic_init(&J.next, 0);
    if (threads > 1 + N / 64) threads = (int)(1 + N / 64);
    if (threads > 64) threads = 64;
    pthread_t th[64];
    int made = 0;
    for (int i = 1; i < threads; i++) if (!pthread_create(&th[made], NULL, worker, &J)) made++;
    worker(&J);
    for (int i = 0; i < made; i++) pthread_join(th[i], NULL);
    return 0;
}
