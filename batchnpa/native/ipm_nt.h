/* The interior-point iteration with the Nesterov-Todd direction. Precision-templated
 * like ipm_kernel.h (same macros, plus SYEVD(J)) and included after it, once per precision.
 *
 * With X = L L^T, Z = K K^T and (K^T L)(K^T L)^T = U D^2 U^T take R = D^-1/2 U^T K^T. Then
 * R X R^T = D, Z = R^T D R, and W = R^T R satisfies W X W = Z. In the scaled space A = R dX R^T,
 * B = R^-T dZ R^-1 the linearized complementarity is A + B = E - D, E = sigma mu D^-1 - J with
 * J_ij = (A' B' + B' A')_ij / (d_i + d_j) from the previous direction (E = 0 in the predictor), and
 *
 *     M_kl = <F_k, W F_l W>,   M dy = w + F*(R^T E R),   dZ = R^T (E - D - A) R.
 *
 * Unlike X^-1 F_l Z of the HKM direction, W F_l W is symmetric: only its upper triangle is formed and
 * read, which halves the two costs that dominate large problems. The price is one eigendecomposition
 * per step. Both step lengths of the predictor come from the two ends of one spectrum. */

/* Extreme eigenvalues of symmetric S (destroyed), each on the safe side: lo <= smallest, hi >= largest */
static void FN(ends)(int n, REAL *S, REAL *v, REAL *p, REAL *d, REAL *e, double *lo, double *hi) {
    *lo = FN(lam_min)(n, S, v, p, d, e);
    if (!hi) return;
    /* the tridiagonal form is still in d, e: the largest eigenvalue is minus the smallest of its negative */
    REAL a = BIG, b = BIG;
    for (int i = 0; i < n; i++) {
        d[i] = -d[i];
        REAL r = (i ? FABS(e[i - 1]) : 0) + (i + 1 < n ? FABS(e[i]) : 0);
        a = MIN(a, d[i] - r); b = MIN(b, d[i]);
    }
    *hi = -FN(sturm_min)(n, d, e, v, a, b);
}
/* T[i,j] = sum_e W[p_e,i] W[q_e,j] for r <= i <= j < n (rounded out to vectors and blocks of four rows);
 * ep, eq: p_e and q_e times the leading dimension */
static void FN(schur_upper)(int n, int r, int ne, const int *ep, const int *eq, const REAL *W, REAL *T) {
    const int ld = LDR(n);
    int i = r & ~3;
    for (; i < n; i += 4) {                          /* rows beyond n are padding of the last block */
        const int rows = MIN(4, n - i);
        for (int j = i & ~(VL - 1); j < ld; j += 2 * VL) {
            const int two = j + VL < ld;
            VEC s0 = bc(0), s1 = s0, s2 = s0, s3 = s0, t0 = s0, t1 = s0, t2 = s0, t3 = s0;
            for (int e = 0; e < ne; e++) {
                const REAL *x = W + ep[e] + i, *z = W + eq[e] + j;
                const VEC c0 = bc(x[0]), c1 = bc(x[1]), c2 = bc(x[2]), c3 = bc(x[3]), u = *(const VEC *)z;
                s0 += c0 * u; s1 += c1 * u; s2 += c2 * u; s3 += c3 * u;
                if (two) { const VEC y = *(const VEC *)(z + VL); t0 += c0 * y; t1 += c1 * y; t2 += c2 * y; t3 += c3 * y; }
            }
            REAL *c = T + i * ld + j;
            const VEC s[4] = {s0, s1, s2, s3}, t[4] = {t0, t1, t2, t3};
            for (int k = 0; k < rows; k++) { *(VEC *)(c + k * ld) = s[k]; if (two) *(VEC *)(c + k * ld + VL) = t[k]; }
        }
    }
}

static int FN(iterate_nt)(const job_t *J, inst_t *I, REAL *mat, REAL *M, REAL *vec, int *ent, REAL *lwk, int *liw,
                      double tol, double target, int max_iter, int patience) {
    const int n = I->n, m = I->m, ld = LDR(n), sz = n * ld, *ptr = I->ptr;
    const size_t vs = LDR8(J->maxm > J->maxn ? J->maxm : J->maxn);
    REAL *q[NMAT], *vecs[NVEC];
    for (int i = 0; i < NMAT; i++) q[i] = mat + (size_t)i * J->maxn * LDR8(J->maxn);
    for (int i = 0; i < NVEC; i++) vecs[i] = vec + (size_t)i * vs;
    REAL *X = q[0], *Z = q[1], *L = q[2], *K = q[3], *Kt = q[4], *G = q[5], *Q = q[6], *R = q[7], *Rt = q[8], *W = q[9],
           *T = q[10], *S = q[11], *A = q[12], *B = q[13], *A2 = q[14], *B2 = q[15], *bZ = q[16], *F0 = q[17], *E = q[18];
    REAL *w = vecs[0], *y = vecs[1], *dy = vecs[2], *by = vecs[4], *r = vecs[5], *t1 = vecs[6], *t2 = vecs[7],
           *t3 = vecs[8], *t4 = vecs[9], *dy2 = vecs[10], *d = vecs[11], *di = vecs[3];
    /* entries of the upper triangle by group: the off-diagonal ones first, then the diagonal ones */
    int *up = ent + n * n, *uptr = I->uptr, nu = 0;
    for (int e = 0; e < ptr[m]; e++) {
        ent[e] = I->pi[e] * ld + I->pj[e];
        I->ep[e] = I->pi[e] * ld; I->eq[e] = I->pj[e] * ld;
    }
    for (int k = 0; k < m; k++) {
        uptr[2 * k] = nu;
        for (int e = ptr[k]; e < ptr[k + 1]; e++) if (I->pi[e] < I->pj[e]) up[nu++] = ent[e];
        uptr[2 * k + 1] = nu;
        for (int e = ptr[k]; e < ptr[k + 1]; e++) if (I->pi[e] == I->pj[e]) up[nu++] = ent[e];
    }
    uptr[2 * m] = nu;
    memset(F0, 0, sizeof(REAL) * sz);
    memset(Z, 0, sizeof(REAL) * sz);
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { F0[i * ld + j] = (REAL)I->F0[i * n + j]; Z[i * ld + j] = (REAL)I->Z[i * n + j]; }
    for (int k = 0; k < m; k++) { w[k] = (REAL)I->w[k]; y[k] = (REAL)I->y[k]; }
    double bg = INFINITY;
    int bi = 0, it, status = 1;
    memcpy(by, y, sizeof(REAL) * m);
    memcpy(bZ, Z, sizeof(REAL) * sz);
    const int mld = LDR(m);
#define TOT(Q, out) for (int k = 0; k < m; k++) { REAL s_ = 0; for (int e_ = ptr[k]; e_ < ptr[k + 1]; e_++) s_ += (Q)[ent[e_]]; (out)[k] = s_; }
#define MAT(v, Q) do { memset(Q, 0, sizeof(REAL) * sz); for (int k = 0; k < m; k++) for (int e_ = ptr[k]; e_ < ptr[k + 1]; e_++) (Q)[ent[e_]] = (v)[k]; } while (0)
    for (it = 0; it <= max_iter; it++) {
        MAT(y, X);
        for (int i = 0; i < sz; i++) X[i] += F0[i];
        TOT(Z, r);
        const double XZ = FN(inner)(n, X, Z);
        double rd = 0, obj = 0;
        for (int k = 0; k < m; k++) { rd += fabs(w[k] + r[k]); obj += w[k] * y[k]; }
        const double g = (fabs(XZ) + rd) / (1 + fabs(obj));
        if (!isfinite(g)) break;
        const int proven = FN(inner)(n, F0, Z) + rd <= target;
        if (g < bg || proven) { bg = g; bi = it; memcpy(by, y, sizeof(REAL) * m); memcpy(bZ, Z, sizeof(REAL) * sz); }
        if (proven) { status = 2; break; }
        if (bg <= tol) { status = 0; break; }
        if (it == max_iter || it - bi >= patience) break;
        /* scaling */
        memcpy(L, X, sizeof(REAL) * sz);
        memcpy(K, Z, sizeof(REAL) * sz);
        if (FN(chol)(n, ld, L, 1) || FN(chol)(n, ld, K, 1)) break;
        for (int i = 0; i < n; i++) for (int j = i + 1; j < ld; j++) L[i * ld + j] = K[i * ld + j] = 0;
        FN(transpose)(n, K, Kt);
        FN(mm)(n, UPPER, Kt, L, G);
        FN(transpose)(n, G, T);
        FN(mm)(n, FULL, G, T, Q);                       /* K^T X K */
        FN(symmetrize)(n, Q);
        {
            char job = 'V', uplo = 'L';
            int nn = n, l = ld, lw = 1 + 6 * n + 2 * n * n, li = 3 + 5 * n, info = 0;
            SYEVD(J)(&job, &uplo, &nn, Q, &l, d, lwk, &lw, liw, &li, &info);
            if (info || !(d[0] > 0)) break;
        }
        for (int i = 0; i < n; i++) { d[i] = SQRT(d[i]); di[i] = 1 / SQRT(d[i]); }
        FN(mm)(n, FULL, Q, Kt, R);                      /* rows of Q: eigenvectors (column-major LAPACK) */
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) R[i * ld + j] *= di[i];
        FN(transpose)(n, R, Rt);
        FN(mm)(n, FULL, Rt, R, W);
        FN(symmetrize)(n, W);
        /* Schur matrix: row l holds M_lk for k >= l, the lower triangle for column-major LAPACK */
        for (int l = 0; l < m; l++) {
            FN(schur_upper)(n, I->first[l], ptr[l + 1] - ptr[l], I->ep + ptr[l], I->eq + ptr[l], W, T);
            REAL *Ml = M + (size_t)l * mld;
            for (int k = l; k < m; k++) {
                REAL s = 0, c = 0;
                int e = uptr[2 * k];
                for (; e < uptr[2 * k + 1]; e++) s += T[up[e]];
                for (; e < uptr[2 * k + 2]; e++) c += T[up[e]];
                Ml[k] = 2 * s + c;
            }
        }
        {
            char uplo = 'L';
            int info = 0, mm_ = m, ll = mld;
            if (m > 200 && POTRF(J)) POTRF(J)(&uplo, &mm_, M, &ll, &info);
            else {
                for (int k = 0; k < m; k++) for (int l = 0; l < k; l++) M[(size_t)k * mld + l] = M[(size_t)l * mld + k];
                FN(chol)(m, mld, M, 0);
            }
            if (info) break;
        }
        const double mu = XZ / n;
        /* one direction for the right-hand side E (NULL: 0): dy, A, B */
#define SCALED(D, out) do { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) (out)[i * ld + j] = (D)[i * ld + j] * di[i] * di[j]; } while (0)
#define DIRECTION(rhs, dy_, A_, B_) do { \
        memcpy(dy_, w, sizeof(REAL) * m); \
        if (rhs) { FN(mm)(n, FULL, Rt, E, T); FN(mm)(n, FULL, T, R, S); TOT(S, r); for (int k = 0; k < m; k++) (dy_)[k] += r[k]; } \
        if (m > 200 && POTRF(J)) FN(chol_solve_upper)(m, mld, M, dy_); else FN(chol_solve)(m, mld, M, dy_); \
        MAT(dy_, S); FN(mm)(n, FULL, R, S, T); FN(mm)(n, FULL, T, Rt, A_); FN(symmetrize)(n, A_); \
        for (int i = 0; i < sz; i++) (B_)[i] = (rhs ? E[i] : 0) - (A_)[i]; \
        for (int i = 0; i < n; i++) (B_)[i * ld + i] -= d[i]; } while (0)
#define STEPLEN(l) ((l) < 0 ? -1.0 / (l) : 1e30)
        DIRECTION(0, dy, A, B);
        double lo, hi;
        SCALED(A, S);
        FN(ends)(n, S, t1, t2, t3, t4, &lo, &hi);
        const double ap = MIN(1.0, STEPLEN(lo)), ad = MIN(1.0, STEPLEN(-1 - hi));
        double aff = XZ;
        for (int i = 0; i < n; i++) aff += d[i] * (ap * A[i * ld + i] + ad * B[i * ld + i]);
        aff = (aff + ap * ad * FN(inner)(n, A, B)) / n;
        const double qm = MIN(ap, ad), pw = 3 * qm * qm > 1 ? 3 * qm * qm : 1;
        double sg = pow(aff > 0 ? aff / mu : 0, pw);
        sg = sg < 1e-6 ? 1e-6 : sg > 1 ? 1 : sg;
        double P = 0, D = 0;
        for (int rep = 0; rep <= J->correctors; rep++) {
            REAL *A1 = rep ? A2 : A, *B1 = rep ? B2 : B, *An = rep ? A : A2, *Bn = rep ? B : B2, *yy = rep ? dy : dy2;
            FN(mm)(n, FULL, A1, B1, T);
            for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++)
                E[i * ld + j] = E[j * ld + i] = -(T[i * ld + j] + T[j * ld + i]) / (d[i] + d[j]);
            for (int i = 0; i < n; i++) E[i * ld + i] += (REAL)(sg * mu) / d[i];
            DIRECTION(1, yy, An, Bn);
            SCALED(An, S); FN(ends)(n, S, t1, t2, t3, t4, &lo, NULL);
            const double p1 = STEPLEN(lo);
            SCALED(Bn, S); FN(ends)(n, S, t1, t2, t3, t4, &lo, NULL);
            const double d1 = STEPLEN(lo);
            if (rep == 0) {
                P = p1; D = d1;
                if (MIN(1.0, 0.95 * P) * MIN(1.0, 0.95 * D) > 0.8) break;
            } else if (MIN(1.0, p1) * MIN(1.0, d1) > 1.02 * MIN(1.0, P) * MIN(1.0, D)) {
                P = p1; D = d1;
                memcpy(dy2, dy, sizeof(REAL) * m);
                memcpy(B2, B, sizeof(REAL) * sz);
            }
        }
        const double f = 0.9 + 0.09 * qm;
        P = MIN(1.0, f * P); D = MIN(1.0, f * D);
        for (int k = 0; k < m; k++) y[k] += (REAL)P * dy2[k];
        FN(mm)(n, FULL, Rt, B2, T);
        FN(mm)(n, FULL, T, R, S);
        for (int i = 0; i < sz; i++) Z[i] += (REAL)D * S[i];
        FN(symmetrize)(n, Z);
    }
    for (int k = 0; k < m; k++) I->y[k] = by[k];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) I->Z[i * n + j] = bZ[i * ld + j];
    I->gap = bg;
    I->iters += it;
    return status;
#undef TOT
#undef MAT
#undef SCALED
#undef DIRECTION
#undef STEPLEN
}
