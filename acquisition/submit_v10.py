"""Experiment design v10 hardware jobs (paper/experiment_design_v10.md). Nothing is submitted without --yes.
  python -m acquisition.submit_v10 <JOB> [--yes] [--plan file.json]
JOBs
  P1   copy pool (strict, today's layout) 4096 shots at a SHORT rep_delay (P1_REP_DELAY); its default-rep_delay
       reference pub is part of LW1 (same day, same circuit).
  LW1  isolated cores i = 1..16 x 8192 (calibration f-hat), embedded full-width n = 60 circuits i = 8, 16 x 8192
       (factorisation test), copy pool reference x 4096 (default rep_delay, for P1).
  LW2 / EXT / F1: built from a plan file written by the local job planner after LW1 (stream lengths from measured f-hat).
Every job: remaining QPU seconds checked first; max_execution_time = conservative estimate (0.41 ms/shot) + 20 s;
counts + usage saved by ibm_common.save_result, per-shot time-ordered arrays saved to data/hardware/<label>_<id>_shots.npz.
API key only from the environment variable IBM_QUANTUM_KEY."""
if __name__ == "__main__":
    import sys, os, time, json
    import numpy as np
    from acquisition.ibm_common import (
        service,
        remaining_seconds,
        load_compiled,
        log_job,
        save_result,
        ROOT,
    )
    from qiskit_ibm_runtime import SamplerV2

    MS_CONS = 0.41
    P1_REP_DELAY = 50e-6
    TAG = "kingston_v10"
    summary = json.load(open(os.path.join(ROOT, "data", "compiled", f"{TAG}_summary.json")))
    POOL = [k for k in summary["order"] if k.startswith("copy_pool_strict")][0]

    def job_P1():
        return dict(
            backend="ibm_kingston",
            tag=TAG,
            rep_delay=P1_REP_DELAY,
            pubs=[("P1pool_short", POOL, 4096)],
        )

    def job_LW1():
        pubs = [(f"LW1core_i{i}_cal", f"core_i{i}", 8192) for i in range(1, 17)]
        pubs += [
            (f"LW1full_i{i}_cal", k, 8192)
            for i in (8, 16)
            for k in summary["order"]
            if k.startswith("full_") and k.endswith(f"_i{i}")
        ]
        pubs += [("P1pool_default", POOL, 4096)]
        return dict(backend="ibm_kingston", tag=TAG, rep_delay=None, pubs=pubs)

    def job_from_plan(name, plan_file):
        P = json.load(open(plan_file))[name]
        return dict(
            backend=P["backend"],
            tag=P["tag"],
            rep_delay=P.get("rep_delay"),
            pubs=[tuple(x) for x in P["pubs"]],
        )

    name = sys.argv[1]
    plan = (
        sys.argv[sys.argv.index("--plan") + 1]
        if "--plan" in sys.argv
        else os.path.join(ROOT, "results", "plan_v10_jobs.json")
    )
    spec = {"P1": job_P1, "LW1": job_LW1}.get(name, lambda: job_from_plan(name, plan))()
    keys = [k for k, _, _ in spec["pubs"]]
    circ_names = sorted(set(c for _, c, _ in spec["pubs"]))
    circs = dict(zip(circ_names, load_compiled(circ_names, tag=spec["tag"])))
    shots = sum(s for _, _, s in spec["pubs"])
    cons = shots * MS_CONS / 1000 + 10
    max_exec = int(cons) + 20
    svc = service()
    rem, _ = remaining_seconds(svc)
    print(
        f"job {name} on {spec['backend']}: {len(keys)} pubs, {shots:,} shots, rep_delay {spec['rep_delay'] or 'default'}; "
        f"conservative {cons:.0f} QPU s, cap {max_exec} s; remaining {rem} s"
    )
    for k, c, s in spec["pubs"]:
        qc = circs[c]
        print(
            f"   {k:22s} {c:24s} {qc.num_qubits:4d} q  {qc.count_ops().get('cz', 0):3d} CZ  {s:6d} shots"
        )
    if "--yes" not in sys.argv:
        sys.exit("dry run only: pass --yes to submit")
    if rem is None or rem < max_exec + 30:
        sys.exit(f"ABORT: {rem} s remaining < cap {max_exec} + 30 s")
    sampler = SamplerV2(mode=svc.backend(spec["backend"]))
    sampler.options.max_execution_time = max_exec
    if spec["rep_delay"] is not None:
        sampler.options.execution.rep_delay = spec["rep_delay"]
    job = sampler.run([(circs[c], None, s) for _, c, s in spec["pubs"]])
    log_job(
        {
            "label": name,
            "job_id": job.job_id(),
            "keys": keys,
            "circuits": [c for _, c, _ in spec["pubs"]],
            "shots": [s for _, _, s in spec["pubs"]],
            "max_execution_time": max_exec,
            "rep_delay": spec["rep_delay"],
            "backend": spec["backend"],
            "compiled_tag": spec["tag"],
        }
    )
    print("submitted", job.job_id(), flush=True)
    t0 = time.time()
    path, out = save_result(job, keys, name)
    arrays = {}
    for k, pub in zip(keys, job.result()):
        bs = pub.data.z.get_bitstrings()
        m = np.frombuffer("".join(bs).encode(), dtype=np.uint8).reshape(len(bs), -1) - ord("0")
        arrays[k] = np.ascontiguousarray(m[:, ::-1])
    np.savez_compressed(
        os.path.join(ROOT, "data", "hardware", f"{name}_{job.job_id()}_shots.npz"), **arrays
    )
    print(
        f"done in {time.time() - t0:.0f} s wall; usage = {out['usage_seconds']} QPU s; saved {path} and shots npz"
    )
    print("remaining after job:", remaining_seconds(svc)[0])
