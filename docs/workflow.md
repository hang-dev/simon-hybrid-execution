# Working with local inputs

Run commands from the repository root. Python module paths replace the old flat script paths. The analysis scripts are research programs and can overwrite files in `results/`. Work on a copy. The repository contains no shots, round records, job manifests or compiled device circuits.

## 1. Offline checks

The unit tests check circuit dimensions, job-script imports and dispatch to the two historical replay layouts. The statevector check uses only Qiskit. Neither requires a native build.

```sh
python -m unittest discover -s tests
python -m circuits.circuits
python -m replay.nts_v10 list
```

## 2. Native libraries

The Python wrappers expect the libraries beside them in `inference/`. For the CPU path use GCC with OpenMP. Windows with MinGW-w64:

```powershell
gcc -O2 -shared -static -fopenmp native/nts_kernel.c -o inference/nts_kernel.dll
gcc -O2 -shared -static -fopenmp native/nts_pass.c -o inference/nts_pass.dll
```

Linux:

```sh
gcc -O2 -shared -fPIC -fopenmp native/nts_kernel.c -o inference/nts_kernel.so
gcc -O2 -shared -fPIC -fopenmp native/nts_pass.c -o inference/nts_pass.so
export NTS_BACKEND=cpu
```

Check both imports with `python -c "from inference import nts_sim, nts_fast"`. The optional HIP kernel is included for reference. The separate accelerated pass library `nts_pass_hip.so` and its source were absent from this release. Use the CPU backend for the packaged build. Set `NTS_BACKEND=cpu` explicitly for Linux workers.

## 3. Analysis stages

Historical identifiers such as `v10` refer to acquisition batches. The suffix `ref5` identifies the reference model from [Singkanipa et al.](https://arxiv.org/abs/2604.27457), independently of manuscript numbering.

| Stage | Python module | Required local inputs |
| --- | --- | --- |
| Calibration checks | `analysis.analyze_lw1`, `analysis.check_parity_corr` | Pilot and calibration arrays |
| Initial replay | `replay.real_nts`, `replay.real_nts_ext` | Matching job A/B and A/B/C shot arrays in `data/hardware/` |
| Distributed replay | `replay.nts_worker`, `replay.nts_v10` | Shot arrays, local job plans where required, a writable results directory |
| Estimates and fits | `analysis.fit_v10`, then `analysis.refit_ref5_poly` | Complete round files in `results/`, then the resulting tables and fits |
| Sensitivity and model checks | `analysis.robust_ref5`, `analysis.gls40_ref5`, `analysis.oos_joint_ref5` | Round files and the estimate table |
| Paired comparisons | `analysis.fig2c_joint` | Matched rounds for both execution modes |

Run a module with `python -m MODULE`. Keep exactly one matching input per job label. Some scripts skip missing series, so check coverage before interpreting results. Local filenames and array keys follow the acquisition scripts. Historical runs may have different filenames after anonymization. Compiled circuit snapshots and cloud job plans are separate inputs.

## 4. Hardware access

The `acquisition` directory is separate from the offline workflow. The submission modules read local circuit files and use IBM Quantum access configured in the environment. A dry run may still access the account. Live submissions can incur charges. Never add credentials, account records or job outputs to Git.
