"""NTS from the ibm_kingston data (no IBM access), following arXiv:2604.27457 Eq. (7), Algorithm 1 (theta = 0.8),
f-hat from separate calibration pubs (Eq. G3), bootstrap with 10 folds / 15,000 resamples (App. D).
  direct : full-width n=61 circuits (Q2); smaller n by dropping leading copy boxes (partial trace, as in [4,5]).
  hybrid : isolated core stream (Q1) + fresh copy bits from the hardware pool (Q3); every bit used at most once.
Per-round results are appended to results/real_nts_rounds.jsonl so the run can be resumed."""
import os, sys, json, glob, math, time
import numpy as np
from inference.nts_sim import run_round, Nw, nts_from_classes, nts_ideal, nts_classical_lb

A = np.load(glob.glob("data/hardware/jobA_*_shots.npz")[0])
B = np.load(glob.glob("data/hardware/jobB_*_shots.npz")[0])
OUT = "results/real_nts_rounds.jsonl"
SMALL = [8, 12, 16, 24, 32, 40, 48, 56, 61]
GRID = {
    "direct": {w: SMALL for w in (3, 4, 5, 6)},
    "hybrid": {
        3: SMALL + [80, 96, 128, 160, 192, 240],
        4: SMALL + [80, 96, 128, 160, 192, 240],
        5: SMALL + [80, 96, 128],
        6: SMALL + [80, 96],
    },
}


def parity_even(m, i):
    return (m[:, :i].sum(axis=1) % 2) == 0


fhat = {
    "hybrid": {i: float(parity_even(A[f"Q1core_i{i}_cal"], i).mean()) for i in range(1, 7)},
    "direct": {i: float(parity_even(A[f"Q2full_i{i}_cal"], i).mean()) for i in range(1, 7)},
}
# ---- copy-bit pool: allocate disjoint segments per weight class (no bit is ever used twice) ----
pool = np.concatenate([B[f"Q3pool_{k:02d}"] for k in range(18)], axis=0).reshape(-1)
nmax_class = {
    i: max(n for w, ns in GRID["hybrid"].items() if w >= i for n in ns) for i in range(1, 7)
}
seg, ptr = {}, 0
for i in range(1, 7):
    S = A[f"Q1core_i{i}_stream"].shape[0]
    need = S * (nmax_class[i] - i)
    seg[i] = pool[ptr : ptr + need].reshape(S, nmax_class[i] - i)
    ptr += need
assert ptr <= pool.size, f"pool too small: need {ptr}, have {pool.size}"


def stream(arm, n, i):
    """S x n query outcomes; columns 0..n-i-1 = copy positions, n-i..n-1 = support (canonical b = 0^(n-i) 1^i)."""
    if arm == "direct":
        m = A[f"Q2full_i{i}_stream"]
        core, copy = m[:, :i], m[:, i : i + (n - i)]
    else:
        core = A[f"Q1core_i{i}_stream"]
        copy = seg[i][:, : n - i]
    return np.ascontiguousarray(np.concatenate([copy, core], axis=1)), np.arange(n - i, n)


def H2(p):
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def rounds_for(arm, n, w, i):
    Z, truth = stream(arm, n, i)
    S = Z.shape[0]
    est = 1.2 * (math.log2(Nw(n, w)) + 3) / (1 - H2(min(fhat[arm][i], 0.999)))
    w0 = max(32, int(math.ceil(1.5 * est / 32) * 32))
    p = 0
    out = []
    while p < S:
        Qw = min(w0, S - p)
        while True:
            q, c, s = run_round(Z[p : p + Qw], w, truth, fhat[arm])
            if s or p + Qw >= S:
                break
            Qw = min(2 * Qw, S - p)
        if not s:
            break  # stream exhausted inside an unfinished round
        out.append((q, int(c)))
        p += q
    return out, S - p


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l)
            done.add((r["arm"], r["w"], r["n"]))
    jobs = sorted(
        [(arm, w, n) for arm in GRID for w in GRID[arm] for n in GRID[arm][w]],
        key=lambda t: Nw(t[2], t[1]),
    )
    print("f-hat hybrid:", {k: round(v, 4) for k, v in fhat["hybrid"].items()})
    print("f-hat direct:", {k: round(v, 4) for k, v in fhat["direct"].items()})
    print(
        f"pool bits used {ptr:,} of {pool.size:,}; {len(jobs) - len(done)} (arm, w, n) points to go",
        flush=True,
    )
    for arm, w, n in jobs:
        if (arm, w, n) in done:
            continue
        t0 = time.time()
        rec = {
            "arm": arm,
            "w": w,
            "n": n,
            "Nw": Nw(n, w),
            "fhat": [fhat[arm][i] for i in range(1, w + 1)],
            "classes": {},
        }
        for i in range(1, w + 1):
            rr, left = rounds_for(arm, n, w, i)
            rec["classes"][i] = {
                "q": [r[0] for r in rr],
                "ok": [r[1] for r in rr],
                "unused_shots": left,
            }
        rec["seconds"] = time.time() - t0
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        Qb = [np.mean(rec["classes"][i]["q"]) for i in range(1, w + 1)]
        pb = [np.mean(rec["classes"][i]["ok"]) for i in range(1, w + 1)]
        print(
            f"{arm:6s} w={w} n={n:3d} N_w={rec['Nw']:.2e}: NTS={nts_from_classes(n, w, Qb, pb):7.2f}  ideal={nts_ideal(n, w):6.2f}  "
            f"classical LB={nts_classical_lb(n, w):9.1f}  rounds/class={min(len(rec['classes'][i]['q']) for i in range(1, w + 1))}  "
            f"min p={min(pb):.3f}  ({rec['seconds']:.0f} s)",
            flush=True,
        )
    print("ALL DONE", flush=True)
