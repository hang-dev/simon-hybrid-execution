"""Main hardware runs on ibm_kingston, split into two jobs. Nothing is submitted without --yes.
  Job A (Q1 + Q2): isolated core and full-width (n=61) circuits for weight classes i=1..6, interleaved by class.
         For each class: separate calibration pub (estimates f-hat, as in [5] App. G) and stream pub.
  Job B (Q3 + Q4): copy-bit pool (18 x 8192 shots, 61 copy boxes each) and weight sweep i=8,16,20,24,28,32.
  Job C (Q5): extra copy-bit pool for the w = 3 extension to n = 1024 (33 x 8192 shots).
Usage:  python -m acquisition.submit_main A|B|C [--yes]"""
if __name__ == "__main__":
    import sys, os, time
    from acquisition.ibm_common import (
        load_compiled,
        log_job,
        remaining_seconds,
        save_result,
        service,
    )
    from qiskit_ibm_runtime import SamplerV2

    MS_PER_SHOT = 0.41
    CAL = 2048
    STREAM = {1: 6144, 2: 6144, 3: 8192, 4: 8192, 5: 10240, 6: 10240}

    def job_A():
        keys, circs = [], []
        core = dict(
            zip(
                [f"core_i{i}" for i in range(1, 7)],
                load_compiled([f"core_i{i}" for i in range(1, 7)]),
            )
        )
        full = dict(
            zip(
                [f"full_n61_i{i}" for i in range(1, 7)],
                load_compiled([f"full_n61_i{i}" for i in range(1, 7)]),
            )
        )
        pubs = []
        for i in range(1, 7):
            for tag, c in [("Q1core", core[f"core_i{i}"]), ("Q2full", full[f"full_n61_i{i}"])]:
                pubs.append((f"{tag}_i{i}_cal", c, CAL))
                pubs.append((f"{tag}_i{i}_stream", c, STREAM[i]))
        return pubs

    def job_B():
        pool = load_compiled(["copy_pool_61"])[0]
        pubs = [(f"Q3pool_{k:02d}", pool, 8192) for k in range(18)]
        q4 = load_compiled([f"core_i{i}" for i in [8, 16, 20, 24, 28, 32]], tag="kingston_q4")
        pubs += [(f"Q4core_i{i}", c, 2048) for i, c in zip([8, 16, 20, 24, 28, 32], q4)]
        return pubs

    def job_C():
        """Extension to n = 1024 for w = 3: fresh copy bits for positions 240..1023 of classes i = 1..3
        (needs 784 x (6144 + 6144 + 8192) = 16.06 M bits; 33 x 8192 x 61 = 16.49 M)."""
        pool = load_compiled(["copy_pool_61"])[0]
        return [(f"Q5pool_{k:02d}", pool, 8192) for k in range(33)]

    which = sys.argv[1]
    pubs = {"A": job_A, "B": job_B, "C": job_C}[which]()
    shots = sum(s for _, _, s in pubs)
    budget = shots * MS_PER_SHOT / 1000 + 10
    max_exec = int(budget * 1.5) + 30
    svc = service()
    rem, u = remaining_seconds(svc)
    print(
        f"job {which}: {len(pubs)} pubs, {shots:,} shots, expected {budget:.0f} QPU s, cap (max_execution_time) {max_exec} s; remaining {rem} s"
    )
    for k, c, s in pubs[:4] + [("...", None, 0)] + pubs[-2:]:
        print(
            f"   {k:18s} {'' if c is None else str(c.count_ops().get('cz', 0)) + ' CZ':8s} {s if s else ''}"
        )
    if "--yes" not in sys.argv:
        sys.exit("dry run only: pass --yes to submit")
    if rem is None or rem < max_exec + 30:
        sys.exit(f"ABORT: {rem} s remaining < cap {max_exec} + 30 s")
    sampler = SamplerV2(mode=svc.backend("ibm_kingston"))
    sampler.options.max_execution_time = max_exec
    job = sampler.run([(c, None, s) for _, c, s in pubs])
    keys = [k for k, _, _ in pubs]
    log_job(
        {
            "label": f"job{which}",
            "job_id": job.job_id(),
            "keys": keys,
            "shots": [s for _, _, s in pubs],
            "max_execution_time": max_exec,
        }
    )
    print("submitted", job.job_id())
    t0 = time.time()
    path, out = save_result(job, keys, f"job{which}")
    print(
        f"done in {time.time()-t0:.0f} s wall; usage = {out['usage_seconds']} QPU s; saved {path}"
    )
    print("remaining after job:", remaining_seconds(svc)[0])
