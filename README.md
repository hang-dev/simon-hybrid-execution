# Hybrid execution of Simon circuits

Research source code for bounded-Hamming-weight Simon experiments. This code-only release excludes measurement records, derived data, circuit snapshots, job plans, credentials and manuscript files. Reproducing the experimental estimates requires separate inputs.

## Working layout

Place this repository in a directory named `code` inside a fresh working directory. Run the analysis one level above that directory. Keep local inputs and results outside the checkout.

- **code/** contains the files in this repository.
- **data/hardware/** holds the local shot arrays expected by the analysis.
- **data/compiled/** holds the compiled circuits and their matching metadata for acquisition.
- **results/** holds intermediate files, including round records and model fits. Use a working copy because analysis scripts can write to this directory.

With a Python 3.11 virtual environment active, install the recorded packages and check Python syntax offline.

    python -m pip install -r code/requirements.txt
    python -m compileall -q code

The accelerated routines require separately built native libraries and a compatible OpenMP or HIP environment.

## Source guide

- circuits.py defines the circuits. nts_sim.py and nts_fast.py provide the inference interfaces. The C and HIP files contain native implementations.
- real_nts.py, real_nts_ext.py and nts_v10.py process hardware measurement streams.
- fit_v10.py, refit_ref5_poly.py, robust_ref5.py, gls40_ref5.py, oos_joint_ref5.py and fig2c_joint.py cover fitting and statistical checks. Historical file names describe analysis stages, not reference numbers.
- ibm_common.py and submit_*.py document hardware acquisition. **These scripts can submit paid jobs.** They need separate IBM access, compatible devices and local circuit files. Do not run them for offline analysis or commit credentials.

This release contains no precompiled binaries or live device configuration. Device availability and calibrations can change.
