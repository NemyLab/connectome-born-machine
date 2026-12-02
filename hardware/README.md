# Hardware run

Scripts for running the trained circuits on IBM processors. **Nothing here submits anything unless
`--submit` is given.**

## Setup (once)

A Python environment with `numpy`, `pandas`, `qiskit`, `qiskit-aer` and `qiskit-ibm-runtime`, and an IBM
account saved with `QiskitRuntimeService.save_account(...)`. The scripts
were tested with qiskit 2.6.2, qiskit-aer 0.18.4 and qiskit-ibm-runtime 0.52.1.

## Steps (run from the repository root)

1. Dry run, no account and no QPU time (about a minute):

       cd hardware
       python submit.py --set pilot --dry-run --transpile-seeds 3
       python analyze.py --dir ../results/hardware/pilot_fake_fez_fractional

2. Look at what would be sent, without sending (needs the account, uses no QPU time):

       python submit.py --set pilot --backend <heron backend> --mode fractional --shots 20000 --repeats 2

3. Send the pilot (two circuits, 20,000 shots each, in the two execution modes that are being compared):

       python submit.py --set pilot --backend <heron backend> --mode fractional --shots 20000 --repeats 2 --submit
       python submit.py --set pilot --backend <heron backend> --mode cz_twirled --shots 20000 --repeats 2 --submit

4. When the jobs are done:

       python collect.py --dir ../results/hardware/pilot_<backend>_fractional
       python analyze.py --dir ../results/hardware/pilot_<backend>_fractional

   and the same for `cz_twirled`. `usage.json` in each folder holds the QPU time used.

The other circuit sets in `manifest.json` are submitted in the same way with `--set <name>`.

## Files

- `manifest.json`: the circuit sets (`pilot`, `main34`, `main100`) and the stored angles they are built from.
- `predictions/`: classical predictions of every circuit and the held-out targets (group statistics only).
- Output per run in `results/hardware/<set>_<backend>_<mode>/`: `submission.json` (job IDs, physical qubits,
  options), `raw/<circuit>.npy` (measured bits, column k = region k, 1 = active), `calibration.npz`
  (readout error per physical qubit), `usage.json`, `aim1_table.csv`.
