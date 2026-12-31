/* Blocked, packed exact histogram pass for Algorithm 1 of [5] (S1 + S2 of paper/postproc_method_v1.md).
 * cols[j*W + t]: bits of position j over the queries of the current round (bit q of word q>>6 = z_q[j], q from the
 * round start). For every candidate b (1 <= |b| = h <= w), with v = XOR of its columns:
 *   k0 = popcount(v bits [0, s)),
 *   for chunk c = 0..B/P-1: pattern_c = bits [s+cP, s+(c+1)P) of v, k_c = k0 + popcount(v bits [s, s+cP)),
 *   C[((h*NC + c)*K1 + k_c)*2^P + pattern_c] += 1,     NC = B/P, K1 = s+B+1.
 * The exact histogram rows H[h, q, k] for q = s+1..s+B follow from C by expansion (nts_fast.py). Same integer
 * counts as nts_kernel.c, therefore the same decisions of Algorithm 1. Requires s % P == 0, B % P == 0, P in {4, 8},
 * s + B <= 64*W. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct { int n, w, W, s, B, P, NC, K1, sw, sb; const uint64_t *cols; int64_t *C; } ctx_t;

static inline void visit(const ctx_t *c, const uint64_t *v, int h) {
    int k = 0;
    for (int t = 0; t < c->sw; t++) k += __builtin_popcountll(v[t]);
    if (c->sb) k += __builtin_popcountll(v[c->sw] & ((1ULL << c->sb) - 1ULL));
    int64_t *base = c->C + (int64_t)h * c->NC * c->K1 * (1 << c->P);
    const int P = c->P, msk = (1 << P) - 1;
    int pos = c->s;
    for (int ch = 0; ch < c->NC; ch++, pos += P) {
        int pat = (int)((v[pos >> 6] >> (pos & 63)) & (uint64_t)msk);   /* P divides 64 and s: never straddles */
        base[((int64_t)ch * c->K1 + k) * (1 << P) + pat]++;
        k += __builtin_popcount((unsigned)pat);
    }
}

static void rec(const ctx_t *c, int start, int depth, const uint64_t *pre, uint64_t *buf) {
    uint64_t *cur = buf + (int64_t)depth * c->W;
    for (int j = start; j < c->n; j++) {
        const uint64_t *col = c->cols + (int64_t)j * c->W;
        for (int t = 0; t < c->W; t++) cur[t] = pre[t] ^ col[t];
        visit(c, cur, depth + 1);
        if (depth + 1 < c->w) rec(c, j + 1, depth + 1, cur, buf);
    }
}


/* ---- fast path: one 64-bit word per column (s + B <= 64) ---- */
static inline void visit1(const ctx_t *c, uint64_t v, int h) {
    int k = __builtin_popcountll(v & ((c->s == 0) ? 0ULL : (~0ULL >> (64 - c->s))));
    int64_t *base = c->C + (int64_t)h * c->NC * c->K1 * (1 << c->P);
    const int P = c->P; const uint64_t msk = (1ULL << P) - 1ULL;
    uint64_t x = v >> c->s;
    for (int ch = 0; ch < c->NC; ch++) {
        int pat = (int)(x & msk); x >>= P;
        base[((int64_t)ch * c->K1 + k) << P | pat]++;
        k += __builtin_popcount((unsigned)pat);
    }
}
static void rec1(const ctx_t *c, int start, int depth, uint64_t pre) {
    const uint64_t *cols = c->cols;
    if (depth + 1 == c->w) {                       /* last level: tight loop */
        for (int j = start; j < c->n; j++) visit1(c, pre ^ cols[j], depth + 1);
        return;
    }
    for (int j = start; j < c->n; j++) {
        uint64_t v = pre ^ cols[j];
        visit1(c, v, depth + 1);
        rec1(c, j + 1, depth + 1, v);
    }
}

__declspec(dllexport) int pass_hist(int n, int w, int W, const uint64_t *cols, int s, int B, int P,
                                    int64_t *C, int nthreads) {
    if ((P != 4 && P != 8) || s % P || B % P || B <= 0 || s + B > 64 * W || w < 1 || w > n) return 2;
    ctx_t base = { n, w, W, s, B, P, B / P, s + B + 1, s >> 6, s & 63, cols, NULL };
    int64_t csz = (int64_t)(w + 1) * base.NC * base.K1 * (1 << P);
    memset(C, 0, csz * sizeof(int64_t));
    if (nthreads > 0) omp_set_num_threads(nthreads);
    int err = 0;
    #pragma omp parallel
    {
        int64_t *loc = (int64_t *)calloc(csz, sizeof(int64_t));
        uint64_t *buf = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)W * (w + 1));
        if (!loc || !buf) {
            #pragma omp atomic write
            err = 1;
        } else {
            ctx_t c = base; c.C = loc;
            #pragma omp for schedule(dynamic, 1)
            for (int j = 0; j < n; j++) {
                const uint64_t *col = cols + (int64_t)j * W;
                if (W == 1) {
                    visit1(&c, col[0], 1);
                    if (w > 1) rec1(&c, j + 1, 1, col[0]);
                } else {
                    for (int t = 0; t < W; t++) buf[t] = col[t];
                    visit(&c, buf, 1);
                    if (w > 1) rec(&c, j + 1, 1, buf, buf);
                }
            }
            #pragma omp critical
            for (int64_t x = 0; x < csz; x++) C[x] += loc[x];
        }
        free(loc); free(buf);
    }
    return err;
}

/* Expansion of the packed counts: H[(h*B + j)*K1 + k] for q = s+1+j (exact integers, host side). */
__declspec(dllexport) void expand_hist(int w, int s, int B, int P, const int64_t *C, int64_t *H) {
    const int NC = B / P, K1 = s + B + 1, NP = 1 << P;
    memset(H, 0, sizeof(int64_t) * (size_t)(w + 1) * B * K1);
    for (int h = 0; h <= w; h++)
        for (int c = 0; c < NC; c++)
            for (int k = 0; k < K1; k++) {
                const int64_t *row = C + (((int64_t)h * NC + c) * K1 + k) * NP;
                for (int pat = 0; pat < NP; pat++) {
                    int64_t x = row[pat];
                    if (!x) continue;
                    int kk = k;
                    for (int r = 0; r < P; r++) {
                        kk += (pat >> r) & 1;
                        H[((int64_t)h * B + c * P + r) * K1 + kk] += x;
                    }
                }
            }
}
