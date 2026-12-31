"""P0 pilot on ibm_kingston: 3 pre-compiled circuits x 4096 shots (core i=4, core i=12, full-width n=61 i=4).
Purpose: measure the real QPU seconds per shot, check bit ordering and signal. Expected usage: about 3-10 s.
Refuses to submit unless at least BUDGET + 30 s remain; max_execution_time caps the job at MAX_EXEC seconds."""
if __name__ == "__main__":
    import sys, os, time, json
    from acquisition.ibm_common import (
        load_compiled,
        log_job,
        remaining_seconds,
        save_result,
        service,
    )
    from qiskit_ibm_runtime import SamplerV2

    KEYS, SHOTS, BUDGET, MAX_EXEC = ["core_i4", "core_i12", "full_n61_i4"], 4096, 15, 60
    if "--yes" not in sys.argv:
        print("dry run only: pass --yes to submit")
    svc = service()
    rem, u = remaining_seconds(svc)
    print(
        f"remaining QPU seconds: {rem} (limit {u.get('usage_limit_seconds')}, period ends {u.get('usage_period', {}).get('end_time')})"
    )
    circs = load_compiled(KEYS)
    for k, c in zip(KEYS, circs):
        print(
            f"  {k}: {c.num_qubits} device qubits, {c.count_ops().get('cz', 0)} CZ, {c.num_clbits} measured bits"
        )
    if "--yes" not in sys.argv:
        sys.exit(0)
    if rem is None or rem < BUDGET + 30:
        sys.exit(f"ABORT: only {rem} s remaining")
    be = svc.backend("ibm_kingston")
    sampler = SamplerV2(mode=be)
    sampler.options.default_shots = SHOTS
    sampler.options.max_execution_time = MAX_EXEC
    job = sampler.run(circs)
    log_job(
        {
            "label": "P0",
            "job_id": job.job_id(),
            "keys": KEYS,
            "shots": SHOTS,
            "max_execution_time": MAX_EXEC,
        }
    )
    print("submitted", job.job_id())
    t0 = time.time()
    path, out = save_result(job, KEYS, "P0")
    print(
        f"done in {time.time()-t0:.0f} s wall; usage = {out['usage_seconds']} QPU s; saved {path}"
    )
    rem2, _ = remaining_seconds(svc)
    print("remaining after job:", rem2)
