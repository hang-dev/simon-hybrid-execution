"""Fig. 2c hybrid-vs-direct NTS test with cross-instance correlations (v15 plan, P0).
All instances of one arm share the class streams (class i serves every w >= i and every n), so one resample draws ONE set
of block picks per (arm, class) and applies it to every (w, n) of that arm (joint bootstrap as robust_ref5.py); hybrid and
direct use different hardware streams and are resampled independently. d = NTS_hyb - NTS_dir over all pairs,
Sigma_d = bootstrap covariance of d (5% shrinkage to the diagonal), T = d' Sigma_d^-1 d, P from chi2 with one dof per pair
and, as a check, from the bootstrap distribution of T recentred on d (null: zero mean difference).
Output: results/fig2c_joint.json.  Run: python -m analysis.fig2c_joint"""
if __name__ == "__main__":
    import os, sys, json
    import numpy as np
    from math import comb
    from scipy.stats import chi2
    from analysis.robust_ref5 import load, fold_sums, point

    K, RES, SHRINK, SEED = 40, 6000, 0.05, 20261205

    def boot(P, picks):
        out = np.empty((RES, len(P)))
        for k, p in enumerate(P):
            fs = fold_sums(p, K)
            we, n = p["w_eff"], p["n"]
            H = np.array([comb(n, i) for i in range(1, we + 1)], float)
            Nt = H.sum()
            Qb = np.empty((RES, we))
            pb = np.empty((RES, we))
            for c, i in enumerate(range(1, we + 1)):
                qs, oks, ns = fs[i]
                pk = picks[i]
                Qb[:, c] = qs[pk].sum(1) / ns[pk].sum(1)
                pb[:, c] = oks[pk].sum(1) / ns[pk].sum(1)
            out[:, k] = (Nt - 1) / Nt * (Qb * H).sum(1) / ((pb * H).sum(1) - 1)
        return out

    rng = np.random.default_rng(SEED)
    res = {}
    for dev, fn in (
        ("kingston", "results/real_nts_rounds.jsonl"),
        ("fez", "results/v10_F1_rounds.jsonl"),
    ):
        R = [r for r in load(fn, dev) if r["w"] in (3, 4, 5, 6)]
        Hd = {(r["w"], r["n"]): r for r in R if r["arm"] == "hybrid"}
        Dd = {(r["w"], r["n"]): r for r in R if r["arm"] == "direct"}
        keys = sorted(set(Hd) & set(Dd))
        ph = {i: rng.integers(0, K, (RES, K)) for i in range(1, 7)}
        pd = {i: rng.integers(0, K, (RES, K)) for i in range(1, 7)}
        bh = boot([Hd[k] for k in keys], ph)
        bd = boot([Dd[k] for k in keys], pd)
        d0 = np.array([point(Hd[k]) - point(Dd[k]) for k in keys])
        D = bh - bd
        S = np.cov(D, rowvar=False)
        S = (1 - SHRINK) * S + SHRINK * np.diag(np.diag(S))
        Si = np.linalg.inv(S)
        T = float(d0 @ Si @ d0)
        Dc = D - D.mean(0)
        Tb = np.einsum("ij,jk,ik->i", Dc, Si, Dc)
        sd = np.sqrt(np.diag(S))
        zdiag = float(((d0 / sd) ** 2).sum())
        corr = np.corrcoef(D, rowvar=False)
        off = corr[~np.eye(len(keys), dtype=bool)]
        res[dev] = dict(
            pairs=len(keys),
            T=T,
            P_chi2=float(chi2.sf(T, len(keys))),
            P_boot=float((Tb >= T).mean()),
            chi2_diag_K40=zdiag,
            P_diag=float(chi2.sf(zdiag, len(keys))),
            mean_abs_corr=float(np.abs(off).mean()),
            mean_diff=float(d0.mean()),
            mean_rel_diff=float(np.mean(d0 / np.array([point(Dd[k]) for k in keys]))),
            max_abs_rel_diff=float(np.max(np.abs(d0 / np.array([point(Dd[k]) for k in keys])))),
        )
        print(dev, json.dumps(res[dev]))
    json.dump(res, open("results/fig2c_joint.json", "w"), indent=1)
