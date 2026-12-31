"""One worker of the multi-DCU NTS post-processing pool.

Each (arm, w, n, i) point is an independent Algorithm-1 replay over its own query stream, so the pool needs
no shared state: worker r of R takes the points with index % R == r and appends its finished points to its own
jsonl shard. Shards are merged by merge_shards.py; a restarted worker skips the points already in its shard,
so the pool is resumable.

  python code/nts_worker.py --rank 0 --size 8 --out results/shards/w0.jsonl [--grid default|ext] [--only w=3,4]

Backend: NTS_BACKEND=hip (default here) with HIP_VISIBLE_DEVICES pinning one DCU per worker; NTS_BACKEND=cpu
falls back to the OpenMP kernel. Both produce the same exact integer histogram, so results do not depend on
how the work was split."""
import os, sys, json, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NTS_BACKEND", "hip")


def load_setup(grid):
    """Reuse the data loading, f-hat estimation, copy-bit pool allocation and rounds_for() of real_nts.py
    (grid 'default') or real_nts_ext.py (grid 'ext'), without running their main loops."""
    src_name = "real_nts.py" if grid == "default" else "real_nts_ext.py"
    src = open(os.path.join(HERE, src_name), encoding="utf-8").read()
    marker = "done = set()" if "done = set()" in src else "\nif __name__"
    ns = {"__file__": os.path.join(HERE, src_name), "__name__": "nts_setup"}
    exec(compile(src.split(marker)[0], src_name, "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default="default", choices=["default", "ext"])
    ap.add_argument("--only", default="", help="comma list of w values to keep, e.g. 3,4")
    ap.add_argument("--arms", default="", help="comma list of arms to keep, e.g. hybrid")
    a = ap.parse_args()

    ns = load_setup(a.grid)
    GRID, Nw, rounds_for = ns["GRID"], ns["Nw"], ns["rounds_for"]
    nts_from_classes, nts_classical_lb = ns["nts_from_classes"], ns["nts_classical_lb"]
    fhat = ns["fhat"]

    keep_w = {int(x) for x in a.only.split(",") if x.strip()}
    keep_arm = {x.strip() for x in a.arms.split(",") if x.strip()}
    jobs = sorted([(arm, w, n) for arm in GRID for w in GRID[arm] for n in GRID[arm][w]],
                  key=lambda t: Nw(t[2], t[1]))                       # cheap points first
    jobs = [j for j in jobs if (not keep_w or j[1] in keep_w) and (not keep_arm or j[0] in keep_arm)]
    mine = [j for k, j in enumerate(jobs) if k % a.size == a.rank]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                              # ignore a half-written last line
            done.add((r["arm"], r["w"], r["n"]))

    print(f"rank {a.rank}/{a.size} on {os.uname()[1]} dev {os.environ.get('HIP_VISIBLE_DEVICES', '-')}: "
          f"{len(mine)} points, {len(done)} already done", flush=True)

    for arm, w, n in mine:
        if (arm, w, n) in done:
            continue
        t0 = time.time()
        rec = {"arm": arm, "w": w, "n": n, "Nw": Nw(n, w), "fhat": [fhat[arm][i] for i in range(1, w + 1)],
               "classes": {}, "host": os.uname()[1], "backend": os.environ["NTS_BACKEND"]}
        for i in range(1, w + 1):
            rr, left = rounds_for(arm, n, w, i)
            rec["classes"][i] = {"q": [r[0] for r in rr], "ok": [r[1] for r in rr], "unused_shots": left}
        rec["seconds"] = time.time() - t0
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush(); os.fsync(fh.fileno())                         # a shard must survive a killed worker
        Qb = [sum(rec["classes"][i]["q"]) / len(rec["classes"][i]["q"]) for i in range(1, w + 1)]
        pb = [sum(rec["classes"][i]["ok"]) / len(rec["classes"][i]["ok"]) for i in range(1, w + 1)]
        print(f"{arm:6s} w={w} n={n:5d} N_w={rec['Nw']:.2e}: NTS={nts_from_classes(n, w, Qb, pb):8.2f}  "
              f"LB={nts_classical_lb(n, w):10.1f}  min p={min(pb):.3f}  ({rec['seconds']:.0f} s)", flush=True)
    print(f"rank {a.rank} DONE", flush=True)


if __name__ == "__main__":
    main()
