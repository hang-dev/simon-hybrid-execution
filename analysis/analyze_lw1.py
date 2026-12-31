"""Analysis of the v10 jobs P1 and LW1 (no IBM access). Output: results/lw1_analysis.json + printed summary.
P1: copy-pool bits at short rep_delay vs default rep_delay (same circuit, same day):
    per-bit bias, lag-1 shot autocorrelation per bit, adjacent-bit correlation within a shot; two-sample tests.
LW1: f-hat(i) = P(even parity of the i core bits) for i = 1..16 with binomial s.e., vs the model (1+lam^(2i-1))/2;
     isolated vs embedded (n = 60, i = 8, 16) chi-square test of the parity probability (factorisation, E2)."""
if __name__ == "__main__":
    import glob, json, math, sys
    import numpy as np
    from scipy import stats

    LAM = 0.97875

    def load(label):
        f = sorted(glob.glob(f"data/hardware/{label}_*_shots.npz"))
        if not f:
            sys.exit(f"no shots for {label}")
        return np.load(f[-1])

    out = {}
    # ---------------- P1 ----------------
    P1 = load("P1")
    L1 = load("LW1")

    def pool_stats(m):
        m = m.astype(np.int8)
        x = 2 * m - 1
        bias = m.mean(axis=0) - 0.5
        lag1 = (x[1:] * x[:-1]).mean(axis=0)
        adj = (x[:, 1:] * x[:, :-1]).mean(axis=0)
        return bias, lag1, adj, m.shape[0]

    res = {}
    for tag, m in (("short", P1["P1pool_short"]), ("default", L1["P1pool_default"])):
        b, l, a, S = pool_stats(m)
        se = 0.5 / math.sqrt(S)
        res[tag] = dict(
            shots=S,
            max_abs_bias=float(np.abs(b).max()),
            mean_abs_bias=float(np.abs(b).mean()),
            bias_chi2=float(((b / se) ** 2).sum()),
            bias_dof=len(b),
            bias_p=float(stats.chi2.sf(((b / se) ** 2).sum(), len(b))),
            lag1_chi2=float(((l * math.sqrt(S - 1)) ** 2).sum()),
            lag1_p=float(stats.chi2.sf(((l * math.sqrt(S - 1)) ** 2).sum(), len(l))),
            adj_chi2=float(((a * math.sqrt(S)) ** 2).sum()),
            adj_p=float(stats.chi2.sf(((a * math.sqrt(S)) ** 2).sum(), len(a))),
        )
    ms, md = P1["P1pool_short"].astype(float), L1["P1pool_default"].astype(float)
    d = ms.mean(0) - md.mean(0)
    se = np.sqrt(ms.mean(0) * (1 - ms.mean(0)) / len(ms) + md.mean(0) * (1 - md.mean(0)) / len(md))
    chi = float(((d / se) ** 2).sum())
    res["short_vs_default"] = dict(
        chi2=chi,
        dof=len(d),
        p=float(stats.chi2.sf(chi, len(d))),
        max_abs_diff=float(np.abs(d).max()),
    )
    res["pass"] = bool(
        res["short_vs_default"]["p"] > 0.01
        and res["short"]["lag1_p"] > 0.01
        and res["short"]["adj_p"] > 0.01
    )
    out["P1"] = res
    print("P1 copy pool:")
    for tag in ("short", "default"):
        r = res[tag]
        print(
            f"  {tag:7s}: shots {r['shots']}, max|bias| {r['max_abs_bias']:.4f}, bias p={r['bias_p']:.3g}, lag-1 p={r['lag1_p']:.3g}, adjacent p={r['adj_p']:.3g}"
        )
    print(
        f"  short vs default: chi2 {chi:.1f}/{len(d)}, p={res['short_vs_default']['p']:.3g}; PASS={res['pass']}"
    )
    # ---------------- LW1 ----------------
    fh = {}
    print("LW1 f-hat (isolated cores):")
    for i in range(1, 17):
        m = L1[f"LW1core_i{i}_cal"][:, :i]
        S = m.shape[0]
        f = float(((m.sum(1) % 2) == 0).mean())
        se = math.sqrt(f * (1 - f) / S)
        model = 0.5 * (1 + LAM ** (2 * i - 1))
        fh[i] = dict(f=f, se=se, model=model, z=(f - model) / se, low_flag=bool(f < model - 0.03))
        print(
            f"  i={i:2d}: f-hat {f:.4f} +- {se:.4f}  model {model:.4f}  diff {f - model:+.4f}"
            + ("  ** LOW (>0.03) **" if fh[i]["low_flag"] else "")
        )
    out["fhat"] = fh
    # fit lambda to the measured f-hat (weighted least squares on log(2f-1) = (2i-1) log lam)
    ii = np.arange(1, 17)
    y = np.array([fh[i]["f"] for i in ii])
    s = np.array([fh[i]["se"] for i in ii])
    g = np.log(2 * y - 1)
    sg = 2 * s / (2 * y - 1)
    x = 2 * ii - 1
    lam_fit = float(np.exp((x * g / sg**2).sum() / (x**2 / sg**2).sum()))
    out["lambda_fit"] = lam_fit
    print(f"  fitted lambda {lam_fit:.5f} (model {LAM})")
    print("LW1 factorisation (isolated vs embedded, parity of the core bits):")
    e2 = {}
    for i in (8, 16):
        key = [k for k in L1.files if k.startswith("LW1full_i") and k.endswith(f"i{i}_cal")][0]
        me = L1[key][:, :i]  # clbits 0..i-1 = core support positions
        fe = float(((me.sum(1) % 2) == 0).mean())
        Se = me.shape[0]
        fi, Si = fh[i]["f"], 8192
        p = (fe * Se + fi * Si) / (Se + Si)
        chi2 = (fe - fi) ** 2 / (p * (1 - p) * (1 / Se + 1 / Si))
        e2[i] = dict(
            f_isolated=fi, f_embedded=fe, chi2=float(chi2), p=float(stats.chi2.sf(chi2, 1))
        )
        print(
            f"  i={i:2d}: isolated {fi:.4f}, embedded {fe:.4f}, chi2 {chi2:.2f}, p={e2[i]['p']:.3g}"
        )
    out["E2"] = e2
    json.dump(out, open("results/lw1_analysis.json", "w"), indent=1)
    print("saved results/lw1_analysis.json")
