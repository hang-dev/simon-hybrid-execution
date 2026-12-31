"""NTS computation following Singkanipa, Kasatkin & Lidar, arXiv:2604.27457 (Eqs. 1, 5, 6, 7 and Algorithm 1).
Exact exhaustive posterior over all candidates b with 1 <= HW(b) <= w, via the C kernel nts_kernel.dll."""
import os, ctypes, math
import numpy as np
from math import comb, log2

HERE = os.path.dirname(os.path.abspath(__file__))
# Backend: Windows -> nts_kernel.dll (OpenMP); Linux -> nts_kernel.so (OpenMP) or, with NTS_BACKEND=hip,
# nts_kernel_hip.so (DCU/GPU; the last argument of posterior_hist is then the device index, use HIP_VISIBLE_DEVICES).
# Both backends return the same exact integer histogram.
BACKEND = os.environ.get("NTS_BACKEND", "cpu")
if os.name == "nt":
    _dll_directory = os.add_dll_directory(HERE)
    _lib = ctypes.CDLL(os.path.join(HERE, "nts_kernel.dll"))
else:
    _lib = ctypes.CDLL(
        os.path.join(HERE, "nts_kernel_hip.so" if BACKEND == "hip" else "nts_kernel.so")
    )
_lib.posterior_hist.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
_lib.posterior_hist.restype = ctypes.c_int
GAMMA, E_EB = 0.5772156649015329, 1.606695152415291


def Nw(n, w):
    return sum(comb(n, j) for j in range(1, min(n, w) + 1))


def nts_ideal(n, w):
    """Eq. (6): interpolation for the ideal quantum player."""
    n, w = int(n), int(w)
    N = Nw(n, w)
    t = N / (2**n - 1)
    return log2(N) + (0.5 + GAMMA / math.log(2)) * (1 - t) + (E_EB - 1) * t


def nts_classical_lb(n, w):
    """Eqs. (3)-(5): classical lower bound."""
    N = Nw(n, w)
    if N == 1:
        return 0.0
    k = math.floor(math.sqrt(2 * N - 7 / 4) + 0.5)
    return k - k * (k - 1) * (k - 2) / (6 * N)


def nts_from_classes(n, w, Qbar, p):
    """Eq. (7): Qbar[i], p[i] for weight classes i = 1..w."""
    h = [comb(n, i) for i in range(1, w + 1)]
    N = sum(h)
    return (
        (N - 1)
        / N
        * sum(hi * q for hi, q in zip(h, Qbar))
        / (sum(hi * pi for hi, pi in zip(h, p)) - 1)
    )


def pack_columns(Z):
    """Z: (Q, n) uint8 array of query outcomes -> (n, W) uint64 column words."""
    Q, n = Z.shape
    W = (Q + 63) // 64
    pad = np.zeros((W * 64, n), dtype=np.uint8)
    pad[:Q] = Z
    bits = pad.reshape(W, 64, n)
    weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))[None, :, None]
    cols = (bits.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)  # (W, n)
    return np.ascontiguousarray(cols.T), W


def posterior_hist(Z, w, nthreads=0):
    Q, n = Z.shape
    cols, W = pack_columns(Z)
    hist = np.zeros((w + 1) * (Q + 1) * (Q + 1), dtype=np.int64)
    err = _lib.posterior_hist(n, w, Q, W, cols.ctypes.data, hist.ctypes.data, nthreads)
    if err:
        raise MemoryError("kernel allocation failed")
    return hist.reshape(w + 1, Q + 1, Q + 1)


def run_round(Z, w, truth, fhat, theta=0.8, nthreads=0):
    """Algorithm 1 on one stream Z (Q x n). truth: index array of the true b. fhat[h] for h = 1..w.
    Returns (queries used, correct?, stopped?)."""
    Q = Z.shape[0]
    H = posterior_hist(Z, w, nthreads)
    tk = np.cumsum(Z[:, truth].sum(axis=1) & 1)  # truth's non-orthogonal count after q queries
    ht = len(truth)
    qs = np.arange(Q + 1)[:, None]
    ks = np.arange(Q + 1)[None, :]
    for q in range(1, Q + 1):
        best = -np.inf
        logZ_terms = []
        for h in range(1, w + 1):
            f = min(max(fhat[h], 1e-12), 1 - 1e-12)
            c = H[h, q, : q + 1]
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
            lp_truth = (q - tk[q - 1]) * math.log(f) + tk[q - 1] * math.log(1 - f)
            return q, bool(abs(lp_truth - best) < 1e-9), True
    return Q, False, False


def sample_stream(n, i, Q, f_true, rng, copy_source=None):
    """Synthetic queries for weight class i with canonical b = 0^(n-i) 1^i.
    With probability f_true the outcome satisfies z.b = 0, otherwise z.b = 1 (likelihood model of App. G).
    copy_source(Q, n-i) can supply the non-support bits (e.g. a hardware copy-bit pool)."""
    Z = np.empty((Q, n), dtype=np.uint8)
    Z[:, : n - i] = (
        rng.integers(0, 2, (Q, n - i), dtype=np.uint8)
        if copy_source is None
        else copy_source(Q, n - i)
    )
    core = rng.integers(0, 2, (Q, i), dtype=np.uint8)
    want = (rng.random(Q) >= f_true).astype(np.uint8)  # desired parity z.b
    core[:, -1] ^= (core.sum(axis=1) & 1).astype(np.uint8) ^ want
    Z[:, n - i :] = core
    return Z, np.arange(n - i, n)
