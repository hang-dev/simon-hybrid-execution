// HIP (Hygon DCU / AMD) port of nts_kernel.c: exhaustive posterior histogram for Algorithm 1 of
// Singkanipa, Kasatkin & Lidar (arXiv:2604.27457, App. G).
// Same contract as the CPU kernel:
//   cols[j*W + t] : bits of position j over queries (bit q of word q>>6 = z_q[j]),
//   hist[(h*(Q+1) + q)*(Q+1) + k] = number of weight-h candidates b (1 <= HW(b) = h <= w) with exactly
//   k non-orthogonal outcomes (z_r . b = 1) among the first q queries, q = 1..Q.
// The result is an exact integer histogram (no pruning, no approximation): it must be bit-for-bit equal
// to the CPU kernel.  Work split: all C(n,h) h-subsets in lexicographic order, contiguous runs per thread;
// per-workgroup uint32 histogram tile in LDS (q-range tiles if the triangle does not fit), flushed with
// 64-bit global atomics.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define MAXWORDS 16          // Q <= 1024
#define MAXH 32
#define BLOCK 256
#define LDS_ENTRIES 12288    // 48 KB of uint32 counters per workgroup

static __device__ __forceinline__ int64_t tri_off(int q, int qlo) {   // offset of row q inside tile [qlo, ...]
    int64_t d = q - qlo;
    return d * (qlo + 1) + d * (d - 1) / 2;
}

static __device__ __forceinline__ uint64_t word_sel(const uint64_t (&v)[MAXWORDS], int idx) {
    uint64_t r = 0;
#pragma unroll
    for (int t = 0; t < MAXWORDS; t++) if (t == idx) r = v[t];
    return r;
}
static __device__ __forceinline__ int prefix_pop(const uint64_t (&v)[MAXWORDS], int q) {   // popcount of bits 0..q-1
    int k = 0;
#pragma unroll
    for (int t = 0; t < MAXWORDS; t++) {
        int lo = t * 64;
        if (lo + 64 <= q) k += __popcll(v[t]);
        else if (lo < q) k += __popcll(v[t] & ((1ULL << (q - lo)) - 1ULL));
    }
    return k;
}

template <int H>
__global__ void __launch_bounds__(BLOCK)
kern(int n, int Q, int W, const uint64_t* __restrict__ cols, const uint64_t* __restrict__ binom, int bstride,
     uint64_t total, uint64_t run_len, uint64_t nruns, int qlo, int qhi, unsigned long long* __restrict__ hist) {
    extern __shared__ uint32_t sh[];
    const int L = qhi - qlo + 1;
    const int S = (int)tri_off(qhi + 1, qlo);
    for (int i = threadIdx.x; i < S; i += BLOCK) sh[i] = 0u;
    __syncthreads();

    const uint64_t T = (uint64_t)gridDim.x * BLOCK;
    const int lane = threadIdx.x & 63;
    const int start = lane % L;                       // stagger the q rows across lanes (no same-address atomics)
    for (uint64_t r = (uint64_t)blockIdx.x * BLOCK + threadIdx.x; r < nruns; r += T) {
        uint64_t first = r * run_len;
        uint64_t cnt = total - first < run_len ? total - first : run_len;
        // unrank `first` (lexicographic) into c[0..H-1]
        int c[H];
        {
            uint64_t rr = first; int x = 0;
#pragma unroll
            for (int t = 0; t < H; t++) {
                while (true) {
                    uint64_t m = binom[(int64_t)(n - 1 - x) * bstride + (H - 1 - t)];
                    if (rr < m) break;
                    rr -= m; x++;
                }
                c[t] = x; x++;
            }
        }
        for (uint64_t e = 0; e < cnt; e++) {
            uint64_t v[MAXWORDS];
#pragma unroll
            for (int t = 0; t < MAXWORDS; t++) v[t] = 0;
#pragma unroll
            for (int s = 0; s < H; s++) {
                const uint64_t* col = cols + (int64_t)c[s] * W;
#pragma unroll
                for (int t = 0; t < MAXWORDS; t++) if (t < W) v[t] ^= col[t];
            }
            // rows q = qlo..qhi, visited starting at qlo+start and wrapping; k = popcount of bits 0..q-1
            int q = qlo + start;
            int k = prefix_pop(v, q);
            int64_t off = tri_off(q, qlo);
            uint64_t cw = word_sel(v, q >> 6) >> (q & 63);        // LSB = z_q (0-based query q)
            for (int s = 0; s < L; s++) {
                atomicAdd(&sh[off + k], 1u);
                if (q == qhi) {                                     // wrap to qlo
                    q = qlo; off = 0; k = prefix_pop(v, q);
                    cw = word_sel(v, q >> 6) >> (q & 63);
                } else {                                            // row q -> row q+1 adds query q
                    k += (int)(cw & 1ULL); cw >>= 1; off += q + 1; q++;
                    if ((q & 63) == 0) cw = word_sel(v, q >> 6);
                }
            }
            // next combination (lexicographic)
            int piv = -1;
#pragma unroll
            for (int t = 0; t < H; t++) if (c[t] != n - H + t) piv = t;
            if (piv < 0) break;
#pragma unroll
            for (int t = 0; t < H; t++) {
                if (t == piv) c[t]++;
                else if (t > piv) c[t] = c[t - 1] + 1;
            }
        }
    }
    __syncthreads();
    // flush tile -> global hist rows (h fixed by caller through the hist pointer offset)
    for (int i = threadIdx.x; i < S; i += BLOCK) {
        uint32_t x = sh[i];
        if (!x) continue;
        // invert offset -> (q, k)
        int q = qlo; int64_t base = 0;
        while (base + q + 1 <= i) { base += q + 1; q++; }
        int k = (int)(i - base);
        atomicAdd(&hist[(int64_t)q * (Q + 1) + k], (unsigned long long)x);
    }
}

#define LAUNCH(h) case h: hipLaunchKernelGGL(kern<h>, dim3(G), dim3(BLOCK), lds, 0, n, Q, W, d_cols, d_binom, bstride, total, run_len, nruns, qlo, qhi, d_hist + (int64_t)h * (Q + 1) * (Q + 1)); break;

extern "C" int posterior_hist(int n, int w, int Q, int W, const uint64_t* cols, int64_t* hist, int device) {
    if (w < 1 || w > MAXH || w > n || W > MAXWORDS || Q > 64 * W || Q < 1) return 2;
    if (hipSetDevice(device) != hipSuccess) return 3;
    int bstride = MAXH + 1;
    // binomial table C(a, b), a = 0..n, b = 0..MAXH, saturating at UINT64_MAX
    size_t bn = (size_t)(n + 1) * bstride;
    uint64_t* hb = (uint64_t*)calloc(bn, sizeof(uint64_t));
    for (int a = 0; a <= n; a++) {
        hb[(size_t)a * bstride] = 1;
        for (int b = 1; b <= MAXH && b <= a; b++) {
            uint64_t x = hb[(size_t)(a - 1) * bstride + b - 1], y = (b <= a - 1) ? hb[(size_t)(a - 1) * bstride + b] : 0;
            hb[(size_t)a * bstride + b] = (x > UINT64_MAX - y) ? UINT64_MAX : x + y;
        }
    }
    int64_t hsz = (int64_t)(w + 1) * (Q + 1) * (Q + 1);
    uint64_t *d_cols = nullptr, *d_binom = nullptr; unsigned long long* d_hist = nullptr;
    int err = 0;
    if (hipMalloc(&d_cols, (size_t)n * W * 8) || hipMalloc(&d_binom, bn * 8) || hipMalloc(&d_hist, hsz * 8)) { err = 4; goto done; }
    hipMemcpy(d_cols, cols, (size_t)n * W * 8, hipMemcpyHostToDevice);
    hipMemcpy(d_binom, hb, bn * 8, hipMemcpyHostToDevice);
    hipMemset(d_hist, 0, hsz * 8);
    {
        int ncu = 60; hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, device);
        for (int h = 1; h <= w; h++) {
            uint64_t total = hb[(size_t)n * bstride + h];
            if (total == UINT64_MAX) { err = 5; goto done; }
            // q tiles so that the triangle fits in LDS
            int qlo = 1;
            while (qlo <= Q) {
                int qhi = qlo;
                while (qhi + 1 <= Q && (int64_t)(qhi + 1 - qlo + 1) * (qlo + 1) + (int64_t)(qhi + 1 - qlo + 1) * (qhi - qlo + 1) / 2 <= LDS_ENTRIES) qhi++;
                int S = (int)((int64_t)(qhi - qlo + 1) * (qlo + 1) + (int64_t)(qhi - qlo + 1) * (qhi - qlo) / 2);
                size_t lds = (size_t)S * 4;
                // grid: enough workgroups; each thread handles contiguous runs; keep per-WG counts < 2^31
                uint64_t G = (uint64_t)ncu * 4;
                while (total / G > (1ULL << 30)) G *= 2;
                uint64_t T = G * BLOCK;
                uint64_t run_len = total / (T * 4) + 1;
                if (run_len > 4096) run_len = 4096;
                uint64_t nruns = (total + run_len - 1) / run_len;
                if (nruns < T) { G = (nruns + BLOCK - 1) / BLOCK; if (G < 1) G = 1; }
                switch (h) { LAUNCH(1) LAUNCH(2) LAUNCH(3) LAUNCH(4) LAUNCH(5) LAUNCH(6) LAUNCH(7) LAUNCH(8)
                             LAUNCH(9) LAUNCH(10) LAUNCH(11) LAUNCH(12) LAUNCH(13) LAUNCH(14) LAUNCH(15) LAUNCH(16)
                             LAUNCH(17) LAUNCH(18) LAUNCH(19) LAUNCH(20) LAUNCH(21) LAUNCH(22) LAUNCH(23) LAUNCH(24)
                             LAUNCH(25) LAUNCH(26) LAUNCH(27) LAUNCH(28) LAUNCH(29) LAUNCH(30) LAUNCH(31) LAUNCH(32) }
                if (hipGetLastError() != hipSuccess) { err = 6; goto done; }
                qlo = qhi + 1;
            }
        }
        if (hipDeviceSynchronize() != hipSuccess) { err = 7; goto done; }
    }
    hipMemcpy(hist, d_hist, hsz * 8, hipMemcpyDeviceToHost);
done:
    if (d_cols) hipFree(d_cols);
    if (d_binom) hipFree(d_binom);
    if (d_hist) hipFree(d_hist);
    free(hb);
    return err;
}
