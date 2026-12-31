"""Bootstrap + scaling fits for all v10 curves together with the 11-24 data (no IBM access).
Same bootstrap (10 folds, 9 of 10 drawn with replacement, 15,000 resamples) and fits (polylog a (log2 N_w)^alpha vs
poly b (N_w - 1)^beta, weighted by the bootstrap sigma, Delta AIC = chi2_poly - chi2_polylog).
Curves
  kingston hybrid w = 3..6 : 11-24 points (real_nts_rounds*.jsonl) + EXT (v10_EXT_rounds.jsonl)
  kingston direct w = 3..6 : 11-24 points
  kingston hybrid w = 7..16: LW2 (v10_LW2_rounds.jsonl); fits on all n (as [5]) and on restricted n > w only
  fez direct / hybrid w = 3..6 : F1 (v10_F1_rounds.jsonl)
Output: results/v10_table.json, results/v10_fits.json, printed summary. Missing input files are skipped."""
if __name__ == "__main__":
    import json, math, sys, os
    import numpy as np
    from math import comb
    from scipy.optimize import curve_fit

    os.environ.setdefault("NTS_BACKEND", "cpu")
    from inference.nts_sim import nts_from_classes, nts_ideal, nts_classical_lb

    RES = 15000
    rng = np.random.default_rng(20261201)

    def load(fn, device, src):
        if not os.path.exists(fn):
            print("missing", fn)
            return []
        out = []
        for l in open(fn):
            r = json.loads(l)
            r["device"] = device
            r["src"] = src
            r.setdefault("w_eff", min(r["n"], r["w"]))
            out.append(r)
        return out

    recs = load("results/real_nts_rounds.jsonl", "kingston", "1124") + load(
        "results/real_nts_rounds_ext.jsonl", "kingston", "1124"
    )
    recs += load("results/v10_EXT_rounds.jsonl", "kingston", "EXT") + load(
        "results/v10_LW2_rounds.jsonl", "kingston", "LW2"
    )
    recs += load("results/v10_F1_rounds.jsonl", "fez", "F1")

    def boot(rec):
        we, n = rec["w_eff"], rec["n"]
        H = np.array([comb(n, i) for i in range(1, we + 1)], float)
        N = H.sum()
        picks = rng.integers(0, 10, (RES, 9))
        Qb = np.empty((RES, we))
        pb = np.empty((RES, we))
        for k, i in enumerate(range(1, we + 1)):
            c = rec["classes"][str(i)]
            q = np.array(c["q"], float)
            ok = np.array(c["ok"], float)
            idx = np.array_split(np.arange(len(q)), 10)
            qs = np.array([q[j].sum() for j in idx])
            oks = np.array([ok[j].sum() for j in idx])
            ns = np.array([len(j) for j in idx])
            Qb[:, k] = qs[picks].sum(1) / ns[picks].sum(1)
            pb[:, k] = oks[picks].sum(1) / ns[picks].sum(1)
        vals = (N - 1) / N * (Qb * H).sum(1) / ((pb * H).sum(1) - 1)
        pt = nts_from_classes(
            n,
            we,
            [np.mean(rec["classes"][str(i)]["q"]) for i in range(1, we + 1)],
            [np.mean(rec["classes"][str(i)]["ok"]) for i in range(1, we + 1)],
        )
        return pt, float(vals.std(ddof=1))

    table = []
    for r in recs:
        pt, sd = boot(r)
        we = r["w_eff"]
        table.append(
            dict(
                device=r["device"],
                src=r["src"],
                arm=r["arm"],
                w=r["w"],
                w_eff=we,
                n=r["n"],
                Nw=r["Nw"],
                nts=pt,
                nts_sd=sd,
                ideal=nts_ideal(r["n"], we),
                lb=nts_classical_lb(r["n"], we),
                p_min=min(float(np.mean(r["classes"][str(i)]["ok"])) for i in range(1, we + 1)),
                rounds_min=min(len(r["classes"][str(i)]["q"]) for i in range(1, we + 1)),
            )
        )
    table.sort(key=lambda t: (t["device"], t["arm"], t["w"], t["n"]))
    json.dump(table, open("results/v10_table.json", "w"), indent=1)

    def polylog(N, a, al):
        return a * np.log2(N) ** al

    def poly(N, b, be):
        return b * (N - 1) ** be

    def fit(T):
        N = np.array([t["Nw"] for t in T], float)
        y = np.array([t["nts"] for t in T])
        s = np.array([t["nts_sd"] for t in T])
        p1, c1m = curve_fit(polylog, N, y, p0=[1, 1.2], sigma=s, absolute_sigma=True, maxfev=50000)
        p2, c2m = curve_fit(poly, N, y, p0=[5, 0.1], sigma=s, absolute_sigma=True, maxfev=50000)
        c1 = float((((y - polylog(N, *p1)) / s) ** 2).sum())
        c2 = float((((y - poly(N, *p2)) / s) ** 2).sum())
        return dict(
            points=len(T),
            n_min=min(t["n"] for t in T),
            n_max=max(t["n"] for t in T),
            Nw_max=max(t["Nw"] for t in T),
            alpha=float(p1[1]),
            alpha_sd=float(math.sqrt(c1m[1, 1])),
            beta=float(p2[1]),
            beta_sd=float(math.sqrt(c2m[1, 1])),
            chi2_polylog=c1,
            chi2_poly=c2,
            dAIC=c2 - c1,
        )

    fits = []
    curves = sorted({(t["device"], t["arm"], t["w"]) for t in table})
    print(
        f"{'device':8s} {'arm':6s} {'w':>2} {'range':10s} {'pts':>3} {'n':>11} {'N_w max':>9} {'alpha':>12} {'beta':>12} {'dAIC':>8}  end NTS / LB"
    )
    for dev, arm, w in curves:
        T = [t for t in table if (t["device"], t["arm"], t["w"]) == (dev, arm, w)]
        for lab, sel in (("all n", T), ("n > w", [t for t in T if t["n"] > w])):
            if len(sel) < 5 or (lab == "n > w" and w <= 6):
                continue
            try:
                f = fit(sel)
            except Exception as e:
                print(dev, arm, w, lab, "fit failed", e)
                continue
            end = max(sel, key=lambda t: t["n"])
            f.update(
                device=dev,
                arm=arm,
                w=w,
                range=lab,
                end_nts=end["nts"],
                end_sd=end["nts_sd"],
                end_lb=end["lb"],
            )
            fits.append(f)
            print(
                f"{dev:8s} {arm:6s} {w:2d} {lab:10s} {f['points']:3d} {f['n_min']:4d}-{f['n_max']:5d} {f['Nw_max']:9.2e} "
                f"{f['alpha']:6.3f}+-{f['alpha_sd']:.3f} {f['beta']:6.3f}+-{f['beta_sd']:.3f} {f['dAIC']:8.1f}  "
                f"{end['nts']:.1f}+-{end['nts_sd']:.1f} / {end['lb']:.0f} (x{end['lb'] / end['nts']:.0f})"
            )
    json.dump(fits, open("results/v10_fits.json", "w"), indent=1)
    print("saved results/v10_table.json, results/v10_fits.json")
