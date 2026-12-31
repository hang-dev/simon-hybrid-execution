"""Extension of the hybrid NTS to w = 3, n = 320..1024 (no IBM access).
Copy columns for positions < 240 - i reuse EXACTLY the job-B allocation of replay/real_nts.py (so results for n <= 240 are
unchanged and the ensemble is the same one, extended); positions beyond come from the job-C pool, allocated disjointly
per class. Within every query each copy bit is a fresh hardware bit. Output: results/real_nts_rounds_ext.jsonl."""
import os, sys, json, glob, math, time
import numpy as np
from inference.nts_sim import run_round, Nw, nts_from_classes, nts_ideal, nts_classical_lb

A = np.load(glob.glob("data/hardware/jobA_*_shots.npz")[0])
B = np.load(glob.glob("data/hardware/jobB_*_shots.npz")[0])
C = np.load(glob.glob("data/hardware/jobC_*_shots.npz")[0])
OUT = "results/real_nts_rounds_ext.jsonl"
W = 3
NS = [320, 384, 512, 640, 768, 896, 1024]
NBASE = 240
fhat = {i: float(((A[f"Q1core_i{i}_cal"][:, :i].sum(1) % 2) == 0).mean()) for i in range(1, 7)}
# --- identical to replay/real_nts.py: job-B pool allocation (nmax per class 240, 240, 240, 240, 128, 96) ---
poolB = np.concatenate([B[f"Q3pool_{k:02d}"] for k in range(18)], axis=0).reshape(-1)
nmax_class = {1: 240, 2: 240, 3: 240, 4: 240, 5: 128, 6: 96}
seg, ptr = {}, 0
for i in range(1, 7):
    S = A[f"Q1core_i{i}_stream"].shape[0]
    need = S * (nmax_class[i] - i)
    seg[i] = poolB[ptr : ptr + need].reshape(S, nmax_class[i] - i)
    ptr += need
# --- job-C pool: extra columns for classes 1..3 ---
poolC = np.concatenate([C[f"Q5pool_{k:02d}"] for k in range(33)], axis=0).reshape(-1)
ext, ptr = {}, 0
for i in range(1, W + 1):
    S = A[f"Q1core_i{i}_stream"].shape[0]
    need = S * (max(NS) - NBASE)
    ext[i] = poolC[ptr : ptr + need].reshape(S, max(NS) - NBASE)
    ptr += need
assert ptr <= poolC.size, f"job-C pool too small: need {ptr}, have {poolC.size}"


def stream(n, i):
    core = A[f"Q1core_i{i}_stream"]
    copy = np.concatenate([seg[i][:, : NBASE - i], ext[i][:, : n - NBASE]], axis=1)
    assert copy.shape[1] == n - i
    return np.ascontiguousarray(np.concatenate([copy, core], axis=1)), np.arange(n - i, n)


def H2(p):
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def rounds_for(n, i):
    Z, truth = stream(n, i)
    S = Z.shape[0]
    est = 1.2 * (math.log2(Nw(n, W)) + 3) / (1 - H2(min(fhat[i], 0.999)))
    w0 = max(32, int(math.ceil(1.5 * est / 32) * 32))
    p = 0
    out = []
    while p < S:
        Qw = min(w0, S - p)
        while True:
            q, c, s = run_round(Z[p : p + Qw], W, truth, fhat)
            if s or p + Qw >= S:
                break
            Qw = min(2 * Qw, S - p)
        if not s:
            break
        out.append((q, int(c)))
        p += q
    return out, S - p


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            done.add(json.loads(l)["n"])
    print(
        f"job-C bits used {ptr:,} of {poolC.size:,}; points to go: {[n for n in NS if n not in done]}",
        flush=True,
    )
    for n in NS:
        if n in done:
            continue
        t0 = time.time()
        rec = {
            "arm": "hybrid",
            "w": W,
            "n": n,
            "Nw": Nw(n, W),
            "fhat": [fhat[i] for i in range(1, W + 1)],
            "copy_bits": "jobB (positions < 240-i) + jobC",
            "classes": {},
        }
        for i in range(1, W + 1):
            rr, left = rounds_for(n, i)
            rec["classes"][i] = {
                "q": [r[0] for r in rr],
                "ok": [r[1] for r in rr],
                "unused_shots": left,
            }
        rec["seconds"] = time.time() - t0
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        Qb = [np.mean(rec["classes"][i]["q"]) for i in range(1, W + 1)]
        pb = [np.mean(rec["classes"][i]["ok"]) for i in range(1, W + 1)]
        print(
            f"hybrid w={W} n={n:4d} N_w={rec['Nw']:.2e}: NTS={nts_from_classes(n, W, Qb, pb):7.2f}  ideal={nts_ideal(n, W):6.2f}  "
            f"classical LB={nts_classical_lb(n, W):9.1f}  rounds/class={min(len(rec['classes'][i]['q']) for i in range(1, W + 1))}  "
            f"min p={min(pb):.3f}  ({rec['seconds']:.0f} s)",
            flush=True,
        )
    print("ALL DONE", flush=True)
