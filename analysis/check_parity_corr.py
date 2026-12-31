"""Core parity vs copy bits in the full-width n = 61 circuits (job A, ibm_kingston, i = 1..6): Pearson r between the
core parity z.b and each of the 61 - i copy bits, cal + stream shots. Product structure predicts r = 0.
Run from the project root:  python -m analysis.check_parity_corr"""
if __name__ == "__main__":
    import glob, json
    import numpy as np

    Z = np.load(glob.glob("data/hardware/jobA_*_shots.npz")[0])
    out = {}
    for i in range(1, 7):
        A = np.concatenate([Z[f"Q2full_i{i}_cal"], Z[f"Q2full_i{i}_stream"]]).astype(float)
        par = A[:, :i].sum(1) % 2
        r = np.array([np.corrcoef(par, A[:, j])[0, 1] for j in range(i, A.shape[1])])
        out[i] = dict(
            shots=int(A.shape[0]),
            pairs=int(len(r)),
            max_abs_r=float(np.max(np.abs(r))),
            se=float(1 / np.sqrt(A.shape[0])),
        )
        print(i, out[i])
    print(
        "overall max |r| = %.4f over %d pairs"
        % (max(v["max_abs_r"] for v in out.values()), sum(v["pairs"] for v in out.values()))
    )
    json.dump(out, open("results/parity_corr.json", "w"), indent=1)
