"""Optimised exact replay of Algorithm 1 of [5] on one query stream.

Same output as rounds_for() in real_nts.py (list of (queries, correct) per round and the unused tail), bit for bit:
  * S2 (packed counting): one pass over all N_w candidates produces, for a block of B queries starting at s, the counts
    C[h, chunk, k_chunk, pattern] (pattern = P query bits); the exact histogram rows H[h, q, k], q = s+1..s+B, follow by
    expansion, so each candidate costs B/P counter increments instead of B.
  * S1 (blocked early stop): blocks are processed in order and every q is checked as soon as its row exists; the round
    stops at the same first q as before, with no window doubling and no recomputation.
The stop test and the correctness test use the same floating-point expressions as nts_sim.run_round.
Backend: NTS_BACKEND=cpu -> inference/nts_pass.dll|.so (OpenMP); NTS_BACKEND=hip -> inference/nts_pass_hip.so (device = HIP index)."""
import os, ctypes, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.environ.get("NTS_BACKEND", "cpu")
if os.name == "nt":
    _dll_directory = os.add_dll_directory(HERE)
    _lib = ctypes.CDLL(os.path.join(HERE, "nts_pass.dll"))
else:
    _lib = ctypes.CDLL(os.path.join(HERE, "nts_pass_hip.so" if BACKEND == "hip" else "nts_pass.so"))
_lib.pass_hist.argtypes = (
    [ctypes.c_int] * 3 + [ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p, ctypes.c_int]
)
_lib.pass_hist.restype = ctypes.c_int
_lib.expand_hist.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 2
_lib.expand_hist.restype = None
P_DEFAULT = 4 if BACKEND == "hip" else 8
DEVICE = int(os.environ.get("NTS_DEVICE", "0"))
STATS = {"passes": 0, "cand_passes": 0, "seconds": 0.0}


def pack(Zs, W):
    """Zs: (L, n) uint8 with L <= 64 W -> (n, W) uint64 column words (bit q of word q>>6 = Zs[q, j])."""
    L, n = Zs.shape
    pad = np.zeros((W * 64, n), dtype=np.uint8)
    pad[:L] = Zs
    b = np.packbits(
        pad.reshape(W, 64, n), axis=1, bitorder="little"
    )  # (W, 8, n) bytes, little-endian bits
    return np.ascontiguousarray(b.transpose(2, 0, 1)).view(np.uint64).reshape(n, W)


_POP = np.array([bin(x).count("1") for x in range(256)], dtype=np.int64)


def expand(C, s, B, P, w):
    """C: (w+1, NC, K1, 2^P) counts -> rows H[h, j, k] for q = s+1+j, j = 0..B-1, k = 0..s+B (exact, in C)."""
    C = np.ascontiguousarray(C, dtype=np.int64)
    H = np.empty((w + 1, B, s + B + 1), dtype=np.int64)
    _lib.expand_hist(w, s, B, P, C.ctypes.data, H.ctypes.data)
    return H


def pass_counts(cols, n, w, s, B, P):
    W = (s + B + 63) // 64
    cw = np.ascontiguousarray(cols[:, :W])
    C = np.zeros((w + 1) * (B // P) * (s + B + 1) * (1 << P), dtype=np.int64)
    err = _lib.pass_hist(
        n, w, W, cw.ctypes.data, s, B, P, C.ctypes.data, DEVICE if BACKEND == "hip" else 0
    )
    if err:
        raise RuntimeError(f"pass_hist error {err}")
    return C.reshape(w + 1, B // P, s + B + 1, 1 << P)


def stop_test(H, q, w, fhat, theta, ht, tkq):
    """Exactly the arithmetic of nts_sim.run_round for one q, given the rows H[h, :q+1] (index h = 1..w)."""
    best = -np.inf
    logZ_terms = []
    for h in range(1, w + 1):
        f = min(max(fhat[h], 1e-12), 1 - 1e-12)
        c = H[h, : q + 1]
        nz = np.nonzero(c)[0]
        if nz.size == 0:
            continue
        lp = (q - nz) * math.log(f) + nz * math.log(1 - f)
        best = max(best, lp.max())
        logZ_terms.append(lp + np.log(c[nz]))
    allt = np.concatenate(logZ_terms)
    m = allt.max()
    logZ = m + math.log(np.exp(allt - m).sum())
    if best - logZ >= math.log(theta):
        f = min(max(fhat[ht], 1e-12), 1 - 1e-12)
        lp_truth = (q - tkq) * math.log(f) + tkq * math.log(1 - f)
        return True, bool(abs(lp_truth - best) < 1e-9)
    return False, False


def schedule(est, P):
    """Block sizes: the first block covers most stopping points, later blocks are short (fewer wasted queries)."""
    B1 = max(P, int(math.ceil(0.9 * est / P)) * P)
    return B1, max(P, 16 if P <= 8 else P)


def replay(Z, truth, w, fhat, est, theta=0.8, P=None, Lpack=512):
    """Rounds of Algorithm 1 over the whole stream Z (S x n), as rounds_for() in real_nts.py."""
    import time

    P = P or P_DEFAULT
    S, n = Z.shape
    ht = len(truth)
    par = (Z[:, truth].sum(axis=1) & 1).astype(np.int64)
    from math import comb

    Ncand = sum(comb(n, h) for h in range(1, w + 1))
    B1, Bn = schedule(est, P)
    p = 0
    out = []
    while p < S:
        L = min(max(Lpack, B1), S - p)
        cols = pack(Z[p : p + L], (max(L, B1) + 63) // 64)
        tk = np.cumsum(par[p:S])
        s = 0
        B = B1
        stopped = False
        cols_rows = L
        while s < S - p:
            if s + B > L and L < S - p:  # extend the packed window
                L = min(max(2 * L, s + B), S - p)
            if s + B > 64 * cols.shape[1] or L > cols_rows:
                cols = pack(Z[p : p + L], (max(L, s + B) + 63) // 64)
            cols_rows = L
            t0 = time.perf_counter()
            Hb = expand(pass_counts(cols, n, w, s, B, P), s, B, P, w)
            STATS["seconds"] += time.perf_counter() - t0
            STATS["passes"] += 1
            STATS["cand_passes"] += Ncand
            for j in range(B):
                q = s + 1 + j
                if q > S - p:
                    break
                st, ok = stop_test(Hb[:, j, :], q, w, fhat, theta, ht, tk[q - 1])
                if st:
                    out.append((q, int(ok)))
                    p += q
                    stopped = True
                    break
            if stopped:
                break
            s += B
            B = Bn
        if not stopped:
            break  # stream exhausted inside a round
    return out, S - p
