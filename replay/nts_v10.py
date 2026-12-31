"""DCU post-processing pool for experiment design v10 (optimised exact replay, inference/nts_fast.py).

Work unit = (dataset, arm, w, n, i): one Algorithm-1 replay of weight class i over its whole query stream. Units are
independent; workers claim them dynamically with exclusive claim files on the shared file system (atomic O_EXCL), so the
pool balances itself and is resumable (a finished unit has a result file; a stale claim can be removed by hand).

  python -m replay.nts_v10 list
  python -m replay.nts_v10 work  --worker NAME [--sets EXT,LW2,F1]          (one per DCU, HIP_VISIBLE_DEVICES pinned)
  python -m replay.nts_v10 merge [--sets EXT,LW2,F1]                         -> results/v10_<set>_rounds.jsonl

Datasets
  EXT : hybrid w = 4 (n = 320..1024), w = 5 (160, 192, 240), w = 6 (128). Core streams and f-hat: job A (11-24), as in
        real_nts.py. Copy bits: job B allocation of real_nts.py (positions < nmax_B - i), job C (classes 1..3 beyond 240,
        allocation of real_nts_ext.py), EXTpool (class 4 beyond 240, class 5 beyond 128, class 6 beyond 96, in that order).
  LW2 : hybrid w = 7..16, n = 2..20 and even n up to the end point (N_w <= 1e9, n <= 62); w_eff = min(n, w).
        Core streams LW2core, f-hat LW1 isolated-core calibration (same day), copy bits LW2pool (classes in order).
  F1  : ibm_fez. direct: full width n = 55 streams, smaller n by dropping trailing copy boxes (partial trace);
        hybrid: F1core streams + F1pool copy bits; f-hat from the matching F1 calibration pubs.
Every copy bit is used at most once within a dataset (asserted)."""
import os, sys, json, glob, math, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from math import comb, log2


def Nw(n, w):
    return sum(comb(n, j) for j in range(1, min(n, w) + 1))


def H2(p):
    return -(p * log2(p) + (1 - p) * log2(1 - p))


def npz(label):
    f = sorted(glob.glob(os.path.join(ROOT, "data", "hardware", f"{label}_*_shots.npz")))
    if not f:
        raise FileNotFoundError(label)
    return np.load(f[-1])


def even(m, i):
    return float(((m[:, :i].sum(axis=1) % 2) == 0).mean())


def pool_bits(Z, prefix):
    keys = sorted(k for k in Z.files if k.startswith(prefix))
    return np.concatenate([Z[k] for k in keys], axis=0).reshape(-1)


# ------------------------------------------------------------------ datasets
SMALL = [8, 12, 16, 24, 32, 40, 48, 56, 61]


class EXT:
    name = "EXT"
    grid = {"hybrid": {4: [320, 384, 512, 640, 768, 896, 1024], 5: [160, 192, 240], 6: [128]}}

    def __init__(self):
        A, B, C, E = npz("jobA"), npz("jobB"), npz("jobC"), npz("EXTpool")
        self.core = {i: A[f"Q1core_i{i}_stream"] for i in range(1, 7)}
        self.fhat = {"hybrid": {i: even(A[f"Q1core_i{i}_cal"], i) for i in range(1, 7)}}
        poolB = np.concatenate([B[f"Q3pool_{k:02d}"] for k in range(18)], axis=0).reshape(-1)
        nB = {1: 240, 2: 240, 3: 240, 4: 240, 5: 128, 6: 96}
        self.seg, ptr = {}, 0
        for i in range(1, 7):
            S = self.core[i].shape[0]
            need = S * (nB[i] - i)
            self.seg[i] = [poolB[ptr : ptr + need].reshape(S, nB[i] - i)]
            ptr += need
        poolC = np.concatenate([C[f"Q5pool_{k:02d}"] for k in range(33)], axis=0).reshape(-1)
        ptr = 0
        for i in range(1, 4):
            S = self.core[i].shape[0]
            need = S * (1024 - 240)
            self.seg[i].append(poolC[ptr : ptr + need].reshape(S, 1024 - 240))
            ptr += need
        poolE = pool_bits(E, "EXTpool")
        ptr = 0
        for i, nmax in ((4, 1024), (5, 240), (6, 128)):
            S = self.core[i].shape[0]
            cols = nmax - nB[i]
            need = S * cols
            assert ptr + need <= poolE.size, f"EXTpool too small at class {i}"
            self.seg[i].append(poolE[ptr : ptr + need].reshape(S, cols))
            ptr += need
        self.seg = {i: np.concatenate(v, axis=1) for i, v in self.seg.items()}

    def stream(self, arm, n, i):
        copy = self.seg[i][:, : n - i]
        assert copy.shape[1] == n - i, (n, i, self.seg[i].shape)
        return np.ascontiguousarray(np.concatenate([copy, self.core[i]], axis=1)), np.arange(
            n - i, n
        )


def lw2_grid():
    g = {}
    for w in range(7, 17):
        ne = w
        while ne + 1 <= 62 and Nw(ne + 1, w) <= 1e9:
            ne += 1
        ns = sorted(set(list(range(2, min(ne, 20) + 1)) + list(range(22, ne + 1, 2)) + [ne]))
        g[w] = ns
    return {"hybrid": g}


class LW2:
    name = "LW2"
    grid = lw2_grid()

    def __init__(self):
        L1, C, P = npz("LW1"), npz("LW2core"), npz("LW2pool")
        plan = json.load(open(os.path.join(ROOT, "results", "plan_v10_jobs.json")))["LW2core"][
            "meta"
        ]
        nmax = {int(k): v for k, v in plan["nmax_class"].items()}
        self.core = {i: C[f"LW2core_i{i}_stream"] for i in range(1, 17)}
        self.fhat = {"hybrid": {i: even(L1[f"LW1core_i{i}_cal"], i) for i in range(1, 17)}}
        pool = pool_bits(P, "LW2pool")
        ptr = 0
        self.seg = {}
        for i in range(1, 17):
            S = self.core[i].shape[0]
            need = S * (nmax[i] - i)
            assert ptr + need <= pool.size, f"LW2pool too small at class {i}"
            self.seg[i] = pool[ptr : ptr + need].reshape(S, nmax[i] - i)
            ptr += need

    def stream(self, arm, n, i):
        copy = self.seg[i][:, : n - i]
        assert copy.shape[1] == n - i
        return np.ascontiguousarray(np.concatenate([copy, self.core[i]], axis=1)), np.arange(
            n - i, n
        )


class F1:
    name = "F1"
    NDIR = 55
    grid = {
        "direct": {w: [8, 12, 16, 24, 32, 40, 48, 55] for w in (3, 4, 5, 6)},
        "hybrid": {
            3: [8, 12, 16, 24, 32, 40, 48, 55, 80, 96, 128, 160, 192, 240],
            4: [8, 12, 16, 24, 32, 40, 48, 55, 80, 96, 128, 160, 192, 240],
            5: [8, 12, 16, 24, 32, 40, 48, 55, 80, 96, 128, 160],
            6: [8, 12, 16, 24, 32, 40, 48, 55, 80, 96],
        },
    }

    def __init__(self):
        C, P = npz("F1core"), npz("F1pool")
        plan = json.load(open(os.path.join(ROOT, "results", "plan_v10_jobs.json")))["F1pool"][
            "meta"
        ]
        nmax = {int(k): v for k, v in plan["nmax_class"].items()}
        self.core = {i: C[f"F1core_i{i}_stream"] for i in range(1, 7)}
        self.full = {i: C[f"F1full_i{i}_stream"] for i in range(1, 7)}
        self.fhat = {
            "hybrid": {i: even(C[f"F1core_i{i}_cal"], i) for i in range(1, 7)},
            "direct": {i: even(C[f"F1full_i{i}_cal"], i) for i in range(1, 7)},
        }
        pool = pool_bits(P, "F1pool")
        ptr = 0
        self.seg = {}
        for i in range(1, 7):
            S = self.core[i].shape[0]
            need = S * (nmax[i] - i)
            assert ptr + need <= pool.size, f"F1pool too small at class {i}"
            self.seg[i] = pool[ptr : ptr + need].reshape(S, nmax[i] - i)
            ptr += need

    def stream(self, arm, n, i):
        if arm == "direct":
            m = self.full[i]
            core, copy = m[:, :i], m[:, i : i + (n - i)]
        else:
            core, copy = self.core[i], self.seg[i][:, : n - i]
        assert copy.shape[1] == n - i
        return np.ascontiguousarray(np.concatenate([copy, core], axis=1)), np.arange(n - i, n)


SETS = {"EXT": EXT, "LW2": LW2, "F1": F1}


def units(sets):
    out = []
    for s in sets:
        for arm, g in SETS[s].grid.items():
            for w, ns in g.items():
                for n in ns:
                    we = min(n, w)
                    for i in range(1, we + 1):
                        out.append((s, arm, w, n, i))
    return out


def ucost(u):
    s, arm, w, n, i = u
    return Nw(n, min(n, w)) * (1 + i)


def uname(u):
    return "{}_{}_w{}_n{}_i{}".format(*u)


RUN = os.path.join(ROOT, "results", "v10_units")


def work(sets, worker):
    os.environ.setdefault("NTS_BACKEND", "hip")
    from inference import nts_fast

    os.makedirs(RUN, exist_ok=True)
    cache = {}
    todo = sorted(units(sets), key=ucost, reverse=True)  # longest first
    print(
        f"worker {worker} on {__import__('platform').node()} dev {os.environ.get('HIP_VISIBLE_DEVICES', '-')}: {len(todo)} units",
        flush=True,
    )
    for u in todo:
        res = os.path.join(RUN, uname(u) + ".json")
        claim = os.path.join(RUN, uname(u) + ".claim")
        if os.path.exists(res):
            continue
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{worker} {__import__('platform').node()} {time.time()}".encode())
        os.close(fd)
        s, arm, w, n, i = u
        if s not in cache:
            cache[s] = SETS[s]()
        D = cache[s]
        we = min(n, w)
        Z, truth = D.stream(arm, n, i)
        fh = D.fhat[arm]
        est = 1.2 * (log2(Nw(n, we)) + 3) / (1 - H2(min(fh[i], 0.999)))
        t0 = time.time()
        rr, left = nts_fast.replay(Z, truth, we, fh, est)
        rec = dict(
            set=s,
            arm=arm,
            w=w,
            n=n,
            i=i,
            w_eff=we,
            Nw=Nw(n, we),
            fhat_i=fh[i],
            q=[r[0] for r in rr],
            ok=[r[1] for r in rr],
            unused_shots=left,
            seconds=time.time() - t0,
            worker=worker,
            host=__import__("platform").node(),
            backend=nts_fast.BACKEND,
        )
        tmp = res + ".tmp"
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, res)
        os.remove(claim)
        print(
            f"{uname(u):28s} N_w={rec['Nw']:.2e} rounds={len(rr):4d} mean q={np.mean(rec['q']):6.2f} "
            f"p={np.mean(rec['ok']):.3f} ({rec['seconds']:.0f} s)",
            flush=True,
        )
    print(f"worker {worker} DONE", flush=True)


def merge(sets):
    from inference.nts_sim import nts_from_classes, nts_classical_lb, nts_ideal

    for s in sets:
        pts = {}
        for u in units([s]):
            cl = pts.setdefault(u[1:4], {})
            f = os.path.join(RUN, uname(u) + ".json")
            if os.path.exists(f):
                cl[u[4]] = json.load(open(f))
        out, missing = [], 0
        for (arm, w, n), cl in sorted(pts.items()):
            we = min(n, w)
            if len(cl) < we:
                missing += 1
                continue
            fh = [cl[i]["fhat_i"] for i in range(1, we + 1)]
            rec = {
                "arm": arm,
                "w": w,
                "n": n,
                "w_eff": we,
                "Nw": Nw(n, we),
                "fhat": fh,
                "set": s,
                "classes": {
                    i: {"q": cl[i]["q"], "ok": cl[i]["ok"], "unused_shots": cl[i]["unused_shots"]}
                    for i in range(1, we + 1)
                },
                "seconds": sum(cl[i]["seconds"] for i in range(1, we + 1)),
            }
            Qb = [np.mean(cl[i]["q"]) for i in range(1, we + 1)]
            pb = [np.mean(cl[i]["ok"]) for i in range(1, we + 1)]
            rec["nts"] = nts_from_classes(n, we, Qb, pb)
            rec["lb"] = nts_classical_lb(n, we)
            rec["ideal"] = nts_ideal(n, we)
            rec["min_rounds"] = min(len(cl[i]["q"]) for i in range(1, we + 1))
            rec["min_p"] = min(pb)
            out.append(rec)
        fn = os.path.join(ROOT, "results", f"v10_{s}_rounds.jsonl")
        with open(fn, "w") as fh_:
            fh_.writelines(json.dumps(r) + "\n" for r in out)
        print(f"{s}: {len(out)} complete points, {missing} incomplete -> {fn}")
        for r in out:
            print(
                f"  {r['arm']:6s} w={r['w']:2d} n={r['n']:5d} N_w={r['Nw']:.2e} NTS={r['nts']:8.2f} ideal={r['ideal']:6.2f} "
                f"LB={r['lb']:10.1f} rounds={r['min_rounds']:4d} min p={r['min_p']:.3f}"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--sets", default="EXT,LW2,F1")
    ap.add_argument("--worker", default="w0")
    a = ap.parse_args()
    sets = [x for x in a.sets.split(",") if x]
    if a.cmd == "list":
        us = units(sets)
        tot = sum(ucost(u) for u in us)
        print(f"{len(us)} units; relative cost {tot:.3e}")
        for s in sets:
            print(f"  {s}: {sum(1 for u in us if u[0] == s)} units")
    elif a.cmd == "work":
        work(sets, a.worker)
    elif a.cmd == "merge":
        os.environ.setdefault("NTS_BACKEND", "cpu")
        merge(sets)
