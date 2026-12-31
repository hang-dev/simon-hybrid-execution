"""Refit every v10 curve with the poly model exactly as written in ref. 5, eq. (9): NTS_poly = b (N_w^beta - 1),
and compare with the form used so far, b (N_w - 1)^beta. Same points, sigmas, selection (all n; n > w for w >= 7) and
Delta AIC = chi2_poly - chi2_polylog (both models have two parameters) as analysis/fit_v10.py.
Reads results/v10_table.json and results/v10_fits.json; writes results/v10_fits_ref5poly.json. Does not touch v10_fits.json."""
if __name__ == "__main__":
    import json
    import numpy as np
    from scipy.optimize import curve_fit

    table = json.load(open("results/v10_table.json"))
    old = json.load(open("results/v10_fits.json"))

    def polylog(N, a, al):
        return a * np.log2(N) ** al

    def poly_old(N, b, be):
        return b * (N - 1) ** be

    def poly_ref5(N, b, be):
        return b * (N**be - 1)

    def chi2(f, p, N, y, s):
        return float((((y - f(N, *p)) / s) ** 2).sum())

    out = []
    print(
        f"{'device':8s} {'arm':6s} {'w':>2} {'range':6s} {'dAIC old':>9} {'dAIC ref5':>10} {'beta old':>9} {'beta ref5':>14}"
    )
    for f in old:
        T = [t for t in table if (t["device"], t["arm"], t["w"]) == (f["device"], f["arm"], f["w"])]
        if f["range"] == "n > w":
            T = [t for t in T if t["n"] > f["w"]]
        N = np.array([t["Nw"] for t in T], float)
        y = np.array([t["nts"] for t in T])
        s = np.array([t["nts_sd"] for t in T])
        p1, _ = curve_fit(polylog, N, y, p0=[1, 1.2], sigma=s, absolute_sigma=True, maxfev=50000)
        best = None
        for b0, be0 in [(5, 0.1), (20, 0.05), (1, 0.2), (100, 0.02), (2, 0.15)]:
            try:
                p3, c3 = curve_fit(
                    poly_ref5, N, y, p0=[b0, be0], sigma=s, absolute_sigma=True, maxfev=200000
                )
            except Exception:
                continue
            c = chi2(poly_ref5, p3, N, y, s)
            if best is None or c < best[0]:
                best = (c, p3, c3)
        c1 = chi2(polylog, p1, N, y, s)
        c3, p3, cov3 = best
        r = dict(
            device=f["device"],
            arm=f["arm"],
            w=f["w"],
            range=f["range"],
            points=len(T),
            dAIC_old=f["dAIC"],
            dAIC_ref5=c3 - c1,
            chi2_polylog=c1,
            chi2_poly_ref5=c3,
            beta_old=f["beta"],
            beta_ref5=float(p3[1]),
            beta_ref5_sd=float(np.sqrt(cov3[1, 1])),
            b_ref5=float(p3[0]),
        )
        out.append(r)
        print(
            f"{r['device']:8s} {r['arm']:6s} {r['w']:2d} {r['range']:6s} {r['dAIC_old']:9.1f} {r['dAIC_ref5']:10.1f} "
            f"{r['beta_old']:9.3f} {r['beta_ref5']:7.3f}+-{r['beta_ref5_sd']:.3f}"
        )
    json.dump(out, open("results/v10_fits_ref5poly.json", "w"), indent=1)
    print("saved results/v10_fits_ref5poly.json")
