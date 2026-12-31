"""GLS with a better-conditioned covariance: joint bootstrap with K = 40 contiguous folds (40 of 40), justified by the
block-length check of analysis/robust_ref5.py (no growth of the s.d. with block length). Reports GLS chi2 and Delta AIC for
the main fit range and for n >= n_cut (n_cut = 16 for w <= 6, w + 4 for w >= 7). Output: results/gls40_ref5.json"""
if __name__ == "__main__":
    import os, sys, json
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(__file__))
    from analysis.robust_ref5 import load, joint_bootstrap, point, both
    from scipy.stats import chi2 as chi2dist

    recs = load("results/real_nts_rounds.jsonl", "kingston") + load(
        "results/real_nts_rounds_ext.jsonl", "kingston"
    )
    recs += load("results/v10_EXT_rounds.jsonl", "kingston") + load(
        "results/v10_LW2_rounds.jsonl", "kingston"
    )
    recs += load("results/v10_F1_rounds.jsonl", "fez")
    rng = np.random.default_rng(20261203)
    out = []
    for dev, arm, w in sorted({(r["device"], r["arm"], r["w"]) for r in recs}):
        P = sorted(
            [r for r in recs if (r["device"], r["arm"], r["w"]) == (dev, arm, w)],
            key=lambda r: r["n"],
        )
        if w >= 7:
            P = [p for p in P if p["n"] > w]
        ns = np.array([p["n"] for p in P])
        N = np.array([p["Nw"] for p in P], float)
        y = np.array([point(p) for p in P])
        cur = joint_bootstrap(P, 40, 40, 6000, rng)
        C0 = np.cov(cur, rowvar=False)
        C = 0.95 * C0 + 0.05 * np.diag(np.diag(C0))
        row = dict(device=dev, arm=arm, w=w)
        for lab, m in (("main", np.ones(len(ns), bool)), ("cut", ns >= (16 if w <= 6 else w + 4))):
            if m.sum() < 5:
                continue
            b = both(N[m], y[m], C[np.ix_(m, m)])
            dof = int(m.sum()) - 2
            b["p_polylog"] = float(chi2dist.sf(b["polylog"]["chi2"], dof))
            b["p_poly"] = float(chi2dist.sf(b["poly"]["chi2"], dof))
            row[lab] = b
        out.append(row)
        s = " | ".join(
            f"{k}: pts {row[k]['points']:2d} chi2 {row[k]['polylog']['chi2']:6.1f}/{row[k]['poly']['chi2']:6.1f} "
            f"dAIC {row[k]['dAIC']:6.1f} beta {row[k]['poly']['p'][1]:.3f} P_pl {row[k]['p_polylog']:.2f}"
            for k in ("main", "cut")
            if k in row
        )
        print(f"{dev:8s} {arm:6s} w={w:2d} {s}", flush=True)
    json.dump(out, open("results/gls40_ref5.json", "w"), indent=1)
