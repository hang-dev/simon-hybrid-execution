/* Exhaustive posterior histogram for Algorithm 1 of Singkanipa, Kasatkin & Lidar (arXiv:2604.27457, App. G).
 * Candidates: all b with 1 <= HW(b) <= w over n positions.
 * Input: cols[j*W + t] = bits of position j over queries (bit q of word q>>6 = z_q[j]).
 * Output: hist[(h*(Q+1) + q)*(Q+1) + k] = number of weight-h candidates with exactly k non-orthogonal
 *         outcomes (z_r . b = 1) among the first q queries, for q = 1..Q.
 * The posterior of every candidate depends only on (h, q, k), so this histogram determines the full
 * posterior distribution after every query exactly (no pruning, no approximation). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

typedef struct { int n, w, Q, W; const uint64_t *cols; int64_t *hist; } ctx_t;

static void visit(const ctx_t *c, const uint64_t *v, int h) {
    int64_t *row = c->hist + ((int64_t)h * (c->Q + 1) + 1) * (c->Q + 1);
    int k = 0;
    for (int q = 0; q < c->Q; q++) {
        k += (int)((v[q >> 6] >> (q & 63)) & 1ULL);
        row[k]++;
        row += c->Q + 1;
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

__declspec(dllexport) int posterior_hist(int n, int w, int Q, int W, const uint64_t *cols, int64_t *hist, int nthreads) {
    int64_t hsz = (int64_t)(w + 1) * (Q + 1) * (Q + 1);
    memset(hist, 0, hsz * sizeof(int64_t));
    if (nthreads > 0) omp_set_num_threads(nthreads);
    int err = 0;
    #pragma omp parallel
    {
        int64_t *loc = (int64_t *)calloc(hsz, sizeof(int64_t));
        uint64_t *buf = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)W * (w + 1));
        uint64_t *zero = (uint64_t *)calloc(W, sizeof(uint64_t));
        if (!loc || !buf || !zero) { 
            #pragma omp atomic write
            err = 1; 
        } else {
            ctx_t c = { n, w, Q, W, cols, loc };
            #pragma omp for schedule(dynamic, 1)
            for (int j = 0; j < n; j++) {
                const uint64_t *col = cols + (int64_t)j * W;
                for (int t = 0; t < W; t++) buf[t] = col[t];
                visit(&c, buf, 1);
                if (w > 1) rec(&c, j + 1, 1, buf, buf);
            }
            #pragma omp critical
            for (int64_t s = 0; s < hsz; s++) hist[s] += loc[s];
        }
        free(loc); free(buf); free(zero);
    }
    return err;
}
