"""Correlation-aware out-of-sample test at w = 4 (ibm_kingston, hybrid). Train n <= 61, test n > 61 share core shots,
so the whole procedure (fit on the training points, predict the held-out points) is repeated inside a joint block
bootstrap (K = 40 contiguous folds, 40 of 40, as analysis/gls40_ref5.py). The covariance of the prediction residuals over
resamples gives a Mahalanobis statistic with one degree of freedom per held-out instance.
Output: results/oos_joint_ref5.json.   Run from the project root: python -m analysis.oos_joint_ref5"""
if __name__ == "__main__":
    import os, sys, json
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(__file__))
    from analysis.robust_ref5 import load, joint_bootstrap, point, polylog, poly
    from scipy.optimize import curve_fit
    from scipy.stats import chi2 as chi2dist

    recs = load("results/real_nts_rounds.jsonl", "kingston") + load(
        "results/v10_EXT_rounds.jsonl", "kingston"
    )
    P = sorted([r for r in recs if r["arm"] == "hybrid" and r["w"] == 4], key=lambda r: r["n"])
    ns = np.array([p["n"] for p in P])
    N = np.array([p["Nw"] for p in P], float)
    y = np.array([point(p) for p in P])
    tr, te = ns <= 61, ns > 61
    print("train n", ns[tr].tolist(), "\ntest n", ns[te].tolist())
    rng = np.random.default_rng(20261204)
    RES = 6000
    cur = joint_bootstrap(P, 40, 40, RES, rng)
    T = {
        (t["n"]): t["nts_sd"]
        for t in json.load(open("results/v10_table.json"))
        if t["device"] == "kingston" and t["arm"] == "hybrid" and t["w"] == 4
    }
    sd = np.array(
        [T[n] for n in ns]
    )  # weights: the main-analysis s.d. (block bootstrap, 9 of 10 folds), as in Fig. 3b
    F = {
        "polylog": (lambda x, a, b: polylog(x, [a, b]), [1, 1.2]),
        "poly": (lambda x, a, b: poly(x, [a, b]), [20, 0.05]),
    }
    out = {"train_n": ns[tr].tolist(), "test_n": ns[te].tolist(), "K": 40, "resamples": RES}
    for name, (f, p0) in F.items():
        p, _ = curve_fit(f, N[tr], y[tr], p0=p0, sigma=sd[tr], absolute_sigma=True, maxfev=200000)
        r = y[te] - f(N[te], *p)
        R = np.empty((RES, te.sum()))
        bad = 0
        for k in range(RES):
            try:
                pk, _ = curve_fit(
                    f, N[tr], cur[k, tr], p0=p, sigma=sd[tr], absolute_sigma=True, maxfev=20000
                )
            except Exception:
                bad += 1
                pk = p
            R[k] = cur[k, te] - f(N[te], *pk)
        S0 = np.cov(R, rowvar=False)
        S = 0.95 * S0 + 0.05 * np.diag(np.diag(S0))
        M = float(r @ np.linalg.solve(S, r))
        dof = int(te.sum())
        naive = float(((r / np.sqrt(np.diag(S0))) ** 2).sum())
        out[name] = dict(
            params=[float(x) for x in p],
            mahalanobis=M,
            dof=dof,
            P=float(chi2dist.sf(M, dof)),
            diag_chi2=naive,
            P_diag=float(chi2dist.sf(naive, dof)),
            failed_refits=bad,
            max_abs_z=float(np.max(np.abs(r) / np.sqrt(np.diag(S0)))),
            mean_abs_corr=float(
                np.abs(np.corrcoef(R, rowvar=False)[np.triu_indices(dof, 1)]).mean()
            ),
        )
        print(
            name,
            {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in out[name].items()
                if k != "params"
            },
            "params",
            np.round(p, 4),
        )
    json.dump(out, open("results/oos_joint_ref5.json", "w"), indent=1)
