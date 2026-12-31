# Hybrid execution of Simon circuits

Source code for bounded-Hamming-weight Simon experiments. The offline examples construct circuits, check their ideal output and list the replay workload. Experimental data are kept separately.

## Quick start

Run from the repository root in a clean Python 3.10 or 3.11 environment.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m circuits.circuits
python -m replay.nts_v10 list
~~~

These commands need no hardware account or experimental files. The tests cover circuit dimensions, module imports and replay dispatch.

## Repository guide

| Directory | Contents |
| --- | --- |
| [circuits](circuits/) | Circuit construction and a statevector check |
| [acquisition](acquisition/) | IBM Quantum acquisition scripts |
| [replay](replay/) | Measurement streams and batch workers |
| [inference](inference/) | Bayesian inference and Python interfaces to native code |
| [native](native/) | C/OpenMP sources and an optional HIP kernel |
| [analysis](analysis/) | Bootstrap estimates, fits and model comparisons |
| [tests](tests/) | Offline checks with no device access |

See the [workflow and build instructions](docs/workflow.md) for dependencies, local file layout, historical naming and limitations of the optional accelerator backend.

**Hardware access** — Submission scripts can incur charges. The public repository excludes measurement records, fit outputs, compiled circuit snapshots, job plans and credentials. Reproducing experimental estimates requires separate inputs.
