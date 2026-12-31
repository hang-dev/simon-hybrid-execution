"""Robustness and chi2 diagnostics with the ref-5 poly model b (N_w^beta - 1) (Singkanipa 2026 eq. 9).
All n of one (device, arm, w) share the same time-ordered core query stream, so one bootstrap resample uses ONE set of
fold picks per weight class for every n of the curve (joint bootstrap,); its sample covariance C is
the full covariance of the curve.  Per curve this script reports
  (1) block-length check: s.d. of the end-point NTS for K = 5, 10, 20, 40 contiguous folds (K drawn of K);
  (2) diagonal (WLS) and covariance-aware (GLS, ridge shrinkage 0.05) fits of polylog and ref-5 poly, chi2 and Delta AIC;
  (3) n_min scan (drop small n) and end-point stability (drop the largest 1 and 2 points), diagonal and GLS;
  (4) sign runs of the polylog residuals.
No IBM access.  Output: results/robust_ref5.json.  Run from the project root:  python -m analysis.robust_ref5"""
import os, sys, json, math
import numpy as np
from math import comb
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("NTS_BACKEND", "cpu")
from inference.nts_sim import nts_from_classes

RES = 4000
SHRINK = 0.05
SEED = 20261203


def load(fn, device):
    if not os.path.exists(fn):
        return []
    out = []
    for l in open(fn):
        r = json.loads(l)
        r["device"] = device
        r.setdefault("w_eff", min(r["n"], r["w"]))
        out.append(r)
    return out


def polylog(N, p):
    return p[0] * np.log2(N) ** p[1]


def jac_polylog(N, p):
    L = np.log2(N)
    return np.stack([L ** p[1], p[0] * L ** p[1] * np.log(L)], axis=1)


def poly(N, p):
    return p[0] * (N ** p[1] - 1.0)


def jac_poly(N, p):
    return np.stack([N ** p[1] - 1.0, p[0] * N ** p[1] * np.log(N)], axis=1)


MODELS = {
    "polylog": (polylog, jac_polylog, [[1.0, 1.2], [3.0, 1.0], [0.5, 1.6]]),
    "poly": (poly, jac_poly, [[20.0, 0.05], [5.0, 0.15], [100.0, 0.01], [2.0, 0.3]]),
}


def fold_sums(rec, K):
    out = {}
    for i in range(1, rec["w_eff"] + 1):
        q = np.asarray(rec["classes"][str(i)]["q"], float)
        ok = np.asarray(rec["classes"][str(i)]["ok"], float)
        idx = np.array_split(np.arange(len(q)), K)
        out[i] = (
            np.array([q[j].sum() for j in idx]),
            np.array([ok[j].sum() for j in idx]),
            np.array([len(j) for j in idx], float),
        )
    return out


def joint_bootstrap(P, K, ndraw, res, rng):
    wmax = max(p["w_eff"] for p in P)
    picks = {i: rng.integers(0, K, (res, ndraw)) for i in range(1, wmax + 1)}
    curves = np.empty((res, len(P)))
    for k, p in enumerate(P):
        fs = fold_sums(p, K)
        we, n = p["w_eff"], p["n"]
        H = np.array([comb(n, i) for i in range(1, we + 1)], float)
        Nt = H.sum()
        Qb = np.empty((res, we))
        pb = np.empty((res, we))
        for c, i in enumerate(range(1, we + 1)):
            qs, oks, ns = fs[i]
            pk = picks[i]
            Qb[:, c] = qs[pk].sum(1) / ns[pk].sum(1)
            pb[:, c] = oks[pk].sum(1) / ns[pk].sum(1)
        curves[:, k] = (Nt - 1) / Nt * (Qb * H).sum(1) / ((pb * H).sum(1) - 1)
    return curves


def point(p):
    we = p["w_eff"]
    return nts_from_classes(
        p["n"],
        we,
        [np.mean(p["classes"][str(i)]["q"]) for i in range(1, we + 1)],
        [np.mean(p["classes"][str(i)]["ok"]) for i in range(1, we + 1)],
    )


def fit(N, y, C, name):
    """Weighted least squares with full covariance C (pass a diagonal C for WLS). Multi-start; returns best."""
    f, jac, starts = MODELS[name]
    L = np.linalg.cholesky(np.linalg.inv(C))
    best = None
    for p0 in starts:
        try:
            sol = least_squares(lambda p: L.T @ (y - f(N, p)), p0, method="lm", max_nfev=20000)
        except Exception:
            continue
        c2 = float(sol.fun @ sol.fun)
        if np.all(np.isfinite(sol.x)) and (best is None or c2 < best[1]):
            best = (sol.x, c2)
    p, c2 = best
    J = jac(N, p)
    V = np.linalg.pinv(J.T @ np.linalg.inv(C) @ J)
    return dict(
        p=[float(x) for x in p], sd=[float(math.sqrt(max(V[k, k], 0))) for k in range(2)], chi2=c2
    )


def both(N, y, C):
    a = fit(N, y, C, "polylog")
    b = fit(N, y, C, "poly")
    return dict(points=len(y), polylog=a, poly=b, dAIC=b["chi2"] - a["chi2"])


def sign_runs(r):
    s = np.sign(r)
    s = s[s != 0]
    return int(1 + np.sum(s[1:] != s[:-1])), int(len(s))


def main():
    recs = load("results/real_nts_rounds.jsonl", "kingston") + load(
        "results/real_nts_rounds_ext.jsonl", "kingston"
    )
    recs += load("results/v10_EXT_rounds.jsonl", "kingston") + load(
        "results/v10_LW2_rounds.jsonl", "kingston"
    )
    recs += load("results/v10_F1_rounds.jsonl", "fez")
    rng = np.random.default_rng(SEED)
    out = []
    curves_keys = sorted({(r["device"], r["arm"], r["w"]) for r in recs})
    for dev, arm, w in curves_keys:
        P = sorted(
            [r for r in recs if (r["device"], r["arm"], r["w"]) == (dev, arm, w)],
            key=lambda r: r["n"],
        )
        if w >= 7:
            P = [p for p in P if p["n"] > w]
        if len(P) < 5:
            continue
        ns = np.array([p["n"] for p in P])
        N = np.array([p["Nw"] for p in P], float)
        y = np.array([point(p) for p in P])
        cur = joint_bootstrap(P, 10, 9, RES, rng)  # same scheme as fit_v10.py (9 of 10 folds)
        C0 = np.cov(cur, rowvar=False)
        sd = np.sqrt(np.diag(C0))
        C = (1 - SHRINK) * C0 + SHRINK * np.diag(np.diag(C0))
        D = np.diag(sd**2)
        corr = np.corrcoef(cur, rowvar=False)
        iu = np.triu_indices(len(P), 1)
        row = dict(
            device=dev,
            arm=arm,
            w=w,
            range="all n" if w <= 6 else "n > w",
            n=ns.tolist(),
            Nw=N.tolist(),
            nts=y.tolist(),
            sd=sd.tolist(),
            mean_abs_corr=float(np.mean(np.abs(corr[iu]))),
            min_corr=float(np.min(corr[iu])),
        )
        # (1) block-length check on the end point and on the median-n point (K of K)
        bl = {}
        for K in (5, 10, 20, 40):
            c = joint_bootstrap(P[-1:], K, K, 3000, rng)[:, 0]
            bl[K] = float(c.std(ddof=1))
        row["block_sd_end"] = bl
        row["block_ratio_5_over_40"] = bl[5] / bl[40]
        # (2) diagonal and GLS
        row["diag"] = both(N, y, D)
        row["gls"] = both(N, y, C)
        r = y - polylog(N, row["diag"]["polylog"]["p"])
        row["polylog_sign_runs"] = sign_runs(r)
        row["polylog_resid_over_sd"] = (r / sd).tolist()
        # (3) n_min scan and end-point stability
        scan = {}
        nmins = [16, 24, 32] if w <= 6 else [w + 4, w + 8]
        for nm in nmins:
            m = ns >= nm
            if m.sum() >= 5:
                scan[f"nmin{nm}"] = dict(
                    diag=both(N[m], y[m], D[np.ix_(m, m)]),
                    gls=both(N[m], y[m], C[np.ix_(m, m)]),
                    n_max=int(ns[m].max()),
                )
        for d in (1, 2):
            m = np.arange(len(ns)) < len(ns) - d
            if m.sum() >= 5:
                scan[f"drop_end{d}"] = dict(
                    diag=both(N[m], y[m], D[np.ix_(m, m)]),
                    gls=both(N[m], y[m], C[np.ix_(m, m)]),
                    n_max=int(ns[m].max()),
                )
        row["scan"] = scan
        out.append(row)
        g, dg = row["gls"], row["diag"]
        print(
            f"{dev:8s} {arm:6s} w={w:2d} pts={len(P):2d} corr={row['mean_abs_corr']:.2f} blk5/40={row['block_ratio_5_over_40']:.2f} | "
            f"diag chi2 {dg['polylog']['chi2']:7.1f}/{dg['poly']['chi2']:7.1f} dAIC {dg['dAIC']:7.1f} beta {dg['poly']['p'][1]:.3f} | "
            f"GLS chi2 {g['polylog']['chi2']:7.1f}/{g['poly']['chi2']:7.1f} dAIC {g['dAIC']:7.1f} beta {g['poly']['p'][1]:.3f} | "
            f"runs {row['polylog_sign_runs']} | "
            + " ".join(
                f"{k}:{v['diag']['dAIC']:.1f}/{v['gls']['dAIC']:.1f}" for k, v in scan.items()
            ),
            flush=True,
        )
    json.dump(out, open("results/robust_ref5.json", "w"), indent=1)
    print("wrote results/robust_ref5.json")


if __name__ == "__main__":
    main()
