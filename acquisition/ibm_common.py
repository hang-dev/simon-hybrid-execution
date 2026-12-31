"""Shared helpers for IBM runs. The API key comes only from the environment variable IBM_QUANTUM_KEY."""
import os, json, datetime
from qiskit import qpy
from qiskit_ibm_runtime import QiskitRuntimeService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def service():
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_QUANTUM_KEY"])


def remaining_seconds(svc):
    u = svc.usage()
    return u.get("usage_remaining_seconds"), u


def load_compiled(keys, tag="kingston_v1"):
    meta = json.load(open(os.path.join(ROOT, "data", "compiled", f"{tag}_summary.json")))
    with open(os.path.join(ROOT, "data", "compiled", f"{tag}.qpy"), "rb") as fh:
        circs = qpy.load(fh)
    idx = {k: j for j, k in enumerate(meta["order"])}
    return [circs[idx[k]] for k in keys]


def log_job(entry):
    entry["logged_utc"] = datetime.datetime.utcnow().isoformat()
    with open(os.path.join(ROOT, "logs", "jobs.jsonl"), "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def save_result(job, keys, label):
    """Save per-circuit counts (bitstrings in Qiskit order: clbit 0 is the RIGHTMOST character) + usage + metrics."""
    res = job.result()
    out = {"job_id": job.job_id(), "label": label, "backend": job.backend().name, "circuits": {}}
    for k, pub in zip(keys, res):
        out["circuits"][k] = {"shots": pub.data.z.num_shots, "counts": pub.data.z.get_counts()}
    try:
        out["usage_seconds"] = job.usage()
    except Exception as e:
        out["usage_seconds"] = f"unavailable: {e}"
    try:
        out["metrics"] = job.metrics()
    except Exception as e:
        out["metrics"] = f"unavailable: {e}"
    path = os.path.join(ROOT, "data", "hardware", f"{label}_{job.job_id()}.json")
    json.dump(out, open(path, "w"), default=str)
    return path, out
