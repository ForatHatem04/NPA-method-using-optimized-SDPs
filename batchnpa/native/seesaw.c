/* Batched see-saw over explicit quantum strategies: native kernel of screen/seesaw.py.
 *
 * Expression a.<A_x> + b.<B_y> + sum c_xy <A_x B_y>, strategy (Psi, A_x, B_y) on C^d x C^d with
 * <A (x) B> = tr(Psi^* A Psi B^T). Each step maximizes over one block exactly, so the value never
 * decreases:  A_x = sign(Psi (a_x + sum_y c_xy B_y^T) Psi^*),  B_y likewise,  Psi = top
 * eigenvector of the Bell operator. An instance stops when its value reaches ``enough`` (for
 * example a certified upper bound minus a tolerance) or its restarts are used up.
 * The result is not trusted: screen.seesaw.strategy_points proves the point it defines.
 * Complex matrices are stored as interleaved (re, im) pairs, row-major. */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4
#define DD (MAXD * MAXD)
typedef struct { double re, im; } cx;
static inline cx add(cx a, cx b) { return (cx){a.re + b.re, a.im + b.im}; }
static inline cx mul(cx a, cx b) { return (cx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline cx mulc(cx a, cx b) { return (cx){a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im}; } /* a conj(b) */
static inline cx scl(double s, cx a) { return (cx){s * a.re, s * a.im}; }

static uint64_t rng_next(uint64_t *s) {                          /* splitmix64 */
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double gauss(uint64_t *s) {
    double u = ((rng_next(s) >> 11) + 1) * 0x1p-53, v = (rng_next(s) >> 11) * 0x1p-53;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

/* cyclic Jacobi for a Hermitian n x n matrix: H = V diag(w) V^*, columns of V */
static void jacobi(int n, cx *H, double *w, cx *V) {
    for (int i = 0; i < n * n; i++) V[i] = (cx){0, 0};
    for (int i = 0; i < n; i++) V[i * n + i].re = 1;
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0, dia = 0;
        for (int i = 0; i < n; i++) {
            dia += H[i * n + i].re * H[i * n + i].re;
            for (int j = i + 1; j < n; j++) off += H[i * n + j].re * H[i * n + j].re + H[i * n + j].im * H[i * n + j].im;
        }
        if (off <= 1e-30 * (dia + off)) break;
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
            cx h = H[p * n + q];
            double r = hypot(h.re, h.im);
            if (r < 1e-300) continue;
            cx ph = scl(1 / r, h);                                /* h = r e^{i phi} */
            double th = (H[q * n + q].re - H[p * n + p].re) / (2 * r);
            double t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(1 + th * th)), c = 1 / sqrt(1 + t * t), s = t * c;
            /* columns: p' = c p - s conj(ph) q,  q' = s ph p + c q */
            for (int k = 0; k < n; k++) {
                cx a = H[k * n + p], b = H[k * n + q];
                H[k * n + p] = add(scl(c, a), scl(-s, mulc(b, ph)));
                H[k * n + q] = add(scl(s, mul(a, ph)), scl(c, b));
                a = V[k * n + p]; b = V[k * n + q];
                V[k * n + p] = add(scl(c, a), scl(-s, mulc(b, ph)));
                V[k * n + q] = add(scl(s, mul(a, ph)), scl(c, b));
            }
            for (int k = 0; k < n; k++) {
                cx a = H[p * n + k], b = H[q * n + k];
                H[p * n + k] = add(scl(c, a), scl(-s, mul(b, ph)));
                H[q * n + k] = add(scl(s, mulc(a, ph)), scl(c, b));
            }
        }
    }
    for (int i = 0; i < n; i++) w[i] = H[i * n + i].re;
}
/* A = sign(O) for Hermitian O, eigenvalue 0 counted as +1 */
static void sign_of(int d, const cx *O, cx *A) {
    if (d == 2) {
        double m = 0.5 * (O[0].re + O[3].re), z = 0.5 * (O[0].re - O[3].re);
        double x = 0.5 * (O[1].re + O[2].re), y = 0.5 * (O[1].im - O[2].im), r = sqrt(x * x + y * y + z * z);
        if (r <= fabs(m) || r < 1e-300) {
            double s = m >= 0 ? 1 : -1;
            A[0] = A[3] = (cx){s, 0}; A[1] = A[2] = (cx){0, 0};
        } else {
            A[0] = (cx){z / r, 0}; A[3] = (cx){-z / r, 0}; A[1] = (cx){x / r, y / r}; A[2] = (cx){x / r, -y / r};
        }
        return;
    }
    cx H[DD], V[DD];
    double w[MAXD];
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++)
        H[i * d + j] = (cx){0.5 * (O[i * d + j].re + O[j * d + i].re), 0.5 * (O[i * d + j].im - O[j * d + i].im)};
    jacobi(d, H, w, V);
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        cx s = {0, 0};
        for (int k = 0; k < d; k++) s = add(s, scl(w[k] >= 0 ? 1 : -1, mulc(V[i * d + k], V[j * d + k])));
        A[i * d + j] = s;
    }
}
/* C = A B, C = A B^*, C = A^* B */
static void mm(int d, const cx *A, const cx *B, cx *C) {
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        cx s = {0, 0};
        for (int k = 0; k < d; k++) s = add(s, mul(A[i * d + k], B[k * d + j]));
        C[i * d + j] = s;
    }
}
static void mmh(int d, const cx *A, const cx *B, cx *C) {
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        cx s = {0, 0};
        for (int k = 0; k < d; k++) s = add(s, mulc(A[i * d + k], B[j * d + k]));
        C[i * d + j] = s;
    }
}
static void mhm(int d, const cx *A, const cx *B, cx *C) {
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        cx s = {0, 0};
        for (int k = 0; k < d; k++) s = add(s, mulc(B[k * d + j], A[k * d + i]));
        C[i * d + j] = s;
    }
}

typedef struct {
    int N, ma, mb, d, restarts, iters;
    const double *coef, *enough;
    const uint64_t *ids;                 /* names the random stream of an instance, wherever it sits */
    uint64_t seed;
    double *Psi, *A, *B, *value;
    int32_t *used;
    atomic_int next;
} job_t;

static double run(const job_t *J, const double *cf, uint64_t s, cx *Psi, cx *A, cx *B, double enough) {
    const int ma = J->ma, mb = J->mb, d = J->d, D = d * d;
    const double *a = cf, *b = cf + ma, *c = b + mb;
    cx R[DD], T[DD], O[DD], W[DD * DD], V[DD * DD];
    double w[DD], n2 = 0, val = -INFINITY;
    for (int i = 0; i < D; i++) { Psi[i] = (cx){gauss(&s), gauss(&s)}; n2 += Psi[i].re * Psi[i].re + Psi[i].im * Psi[i].im; }
    for (int i = 0; i < D; i++) Psi[i] = scl(1 / sqrt(n2), Psi[i]);
    for (int y = 0; y < mb; y++) {
        for (int i = 0; i < D; i++) O[i] = (cx){gauss(&s), gauss(&s)};
        for (int i = 0; i < d; i++) for (int j = 0; j <= i; j++) {
            cx h = {0.5 * (O[i * d + j].re + O[j * d + i].re), 0.5 * (O[i * d + j].im - O[j * d + i].im)};
            O[i * d + j] = h; O[j * d + i] = (cx){h.re, -h.im};
        }
        sign_of(d, O, B + y * D);
    }
    int calm = 0;
    for (int it = 0; it < J->iters; it++) {
        for (int x = 0; x < ma; x++) {                            /* R = a_x + sum_y c_xy B_y^T */
            for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
                cx r = {i == j ? a[x] : 0, 0};
                for (int y = 0; y < mb; y++) r = add(r, scl(c[x * mb + y], B[y * D + j * d + i]));
                R[i * d + j] = r;
            }
            mm(d, Psi, R, T); mmh(d, T, Psi, O); sign_of(d, O, A + x * D);
        }
        for (int y = 0; y < mb; y++) {                            /* B_y = sign((Psi^* R Psi)^T) */
            for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
                cx r = {i == j ? b[y] : 0, 0};
                for (int x = 0; x < ma; x++) r = add(r, scl(c[x * mb + y], A[x * D + i * d + j]));
                R[i * d + j] = r;
            }
            mm(d, R, Psi, T); mhm(d, Psi, T, O);
            for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) R[i * d + j] = O[j * d + i];
            sign_of(d, R, B + y * D);
        }
        /* Bell operator W[(i,k),(j,l)] = sum_x A_x[i,j] (a_x delta + sum_y c_xy B_y)[k,l] + delta b.B */
        memset(W, 0, sizeof(cx) * D * D);
        for (int x = 0; x <= ma; x++) {
            for (int k = 0; k < D; k++) R[k] = (cx){0, 0};
            if (x < ma) for (int k = 0; k < d; k++) R[k * d + k].re = a[x];
            for (int y = 0; y < mb; y++) {
                double f = x < ma ? c[x * mb + y] : b[y];
                for (int k = 0; k < D; k++) R[k] = add(R[k], scl(f, B[y * D + k]));
            }
            for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
                cx q = x < ma ? A[x * D + i * d + j] : (cx){i == j, 0};
                if (q.re == 0 && q.im == 0) continue;
                for (int k = 0; k < d; k++) for (int l = 0; l < d; l++)
                    W[(i * d + k) * D + j * d + l] = add(W[(i * d + k) * D + j * d + l], mul(q, R[k * d + l]));
            }
        }
        jacobi(D, W, w, V);
        int top = 0;
        for (int i = 1; i < D; i++) if (w[i] > w[top]) top = i;
        for (int i = 0; i < D; i++) Psi[i] = V[i * D + top];
        double gain = w[top] - val;
        val = w[top];
        if (val >= enough) break;
        calm = gain < 1e-13 * (1 + fabs(val)) ? calm + 1 : 0;
        if (calm >= 2) break;
    }
    return val;
}
static void *worker(void *arg) {
    job_t *J = arg;
    const int D = J->d * J->d, m = J->ma + J->mb + J->ma * J->mb;
    cx Psi[DD], A[16 * DD], B[16 * DD];
    for (;;) {
        int n = atomic_fetch_add(&J->next, 1);
        if (n >= J->N) return NULL;
        double best = -INFINITY;
        int r = 0;
        for (; r < J->restarts && best < J->enough[n]; r++) {
            uint64_t s = J->seed + 0x632be59bd9b4e019ull * J->ids[n] + 0xd6e8feb86659fd93ull * (uint64_t)r;
            rng_next(&s);
            double v = run(J, J->coef + (size_t)n * m, s, Psi, A, B, J->enough[n]);
            if (v > best) {
                best = v;
                memcpy(J->Psi + (size_t)n * 2 * D, Psi, sizeof(cx) * D);
                memcpy(J->A + (size_t)n * 2 * D * J->ma, A, sizeof(cx) * D * J->ma);
                memcpy(J->B + (size_t)n * 2 * D * J->mb, B, sizeof(cx) * D * J->mb);
            }
        }
        J->value[n] = best;
        J->used[n] = r;
    }
}
int npa_seesaw(int N, int ma, int mb, int d, int restarts, int iters, uint64_t seed, const uint64_t *ids,
               const double *coef, const double *enough, int threads, double *Psi, double *A, double *B, double *value, int32_t *used) {
    if (d < 1 || d > MAXD || ma > 16 || mb > 16) return 1;
    job_t J = {.N = N, .ma = ma, .mb = mb, .d = d, .restarts = restarts, .iters = iters, .coef = coef,
               .enough = enough, .ids = ids, .seed = seed, .Psi = Psi, .A = A, .B = B, .value = value, .used = used};
    atomic_init(&J.next, 0);
    if (threads > N) threads = N;
    pthread_t *th = malloc(sizeof(pthread_t) * (threads > 0 ? threads : 1));
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 4 << 20);
    int made = 0;
    for (int i = 1; th && i < threads; i++) if (!pthread_create(&th[made], &at, worker, &J)) made++;
    worker(&J);
    for (int i = 0; i < made; i++) pthread_join(th[i], NULL);
    pthread_attr_destroy(&at);
    free(th);
    return 0;
}
