# connectome-born-machine

Code, circuits, raw measurement outcomes and result tables of the study
"Connectome-guided qubit layout for a quantum generative model of brain activity" (Milan Nemy).

Preprint: [arXiv:2612.13528](https://arxiv.org/abs/2612.13528).

An instantaneous quantum polynomial (IQP) circuit Born machine with one qubit per brain region is trained
classically on binarised resting-state fMRI of the Human Connectome Project and sampled on two IBM quantum
processors (`ibm_aachen`, `ibm_berlin`). The circuit has one two-qubit gate on each coupler of a fixed patch
of qubits; the structural connectome from diffusion MRI determines which region is assigned to which qubit.
The circuits are classically simulable; no quantum advantage is claimed.

## Contents

| Path | Content |
|---|---|
| `src/cbm/` | Library: classical estimator and training of IQP circuits (`fast.py`), circuits (`circuits.py`), layout search (`graphs.py`), binary representations and surrogates (`representations.py`), classical reference models (`baselines.py`), data access (`data.py`) |
| `experiments/` | Analysis scripts, numbered in the order in which they were written (`r2_*` to `r21_*`) |
| `hardware/` | Submission, collection and analysis of the runs on the quantum processors; see `hardware/README.md` |
| `figures/` | Figures 1 to 5 of the article at the final width of 170 mm, as PDF and SVG (vector) and as PNG and TIFF (600 dpi) |
| `results/hardware/` | One folder per run: submitted circuits and settings (`submission.json`), raw measurement outcomes (`raw/*.npy`), calibration, usage and the table of outcome measures (`aim1_table.csv`) |
| `results/paper/` | Tables of the statistical analyses and the supplementary tables (`supplement/`, CSV and xlsx) |
| `results/replication200/` | Replication with the Schaefer parcellation with 200 regions |
| `tests/` | Tests of the classical estimator against exact state-vector simulation |
| `tools/` | Scripts that pack the EBRAINS datasets into the files expected in `data/` |

The repository also contains the scripts and results of earlier classical analyses (`r2_*`, `run_check.py`,
`results/round2`) and of the preliminary hardware runs (`results/hardware/pilot*`). The article describes the
final analysis.

## Manuscript items and scripts

| Item | Script |
|---|---|
| Selection of patches, layouts and trained circuits at 34 areas and 100 regions | `experiments/r7_device_native.py` |
| Layout rules at 34 areas | `experiments/r10_placement_variants.py` |
| Layout rules at 100 regions | `experiments/r17_berlin100_rules.py`, `experiments/r18_rules100_endpoints.py` |
| Bootstrap intervals, random assignments and p-values, classical reference models, robustness | `experiments/r12_paper_stats.py` |
| Upper reference of the coupler share | `experiments/r14_oracle_and_variance.py` |
| Coupler share of single annealing runs | `experiments/r15_search_distribution.py` |
| Replication at 200 regions | `experiments/r16_replication200.py` |
| Hardware explained share of each circuit | `hardware/analyze.py` |
| Figures 1, 3 and 5 | `experiments/r21_paper_figures.py` |
| Figure 2 | `experiments/r13_layout_figure.py` |
| Figure 4 | `experiments/r19_rules_figure.py` |
| Supplementary tables S1 to S6 | `experiments/r20_supplementary_tables.py` |
| Appendix A (binary representation) | `experiments/r3_*.py` |
| Appendix C (design of the circuit) | `experiments/r4_*.py`, `experiments/r5_*.py` |
| Appendix D (statistics of whole patterns) | `experiments/r8_aim2.py` |

## Data

The repository contains no rs-fMRI or diffusion MRI data. The regional rs-fMRI signals and the structural
connectomes of 200 subjects of the Human Connectome Project are available from EBRAINS
(doi:10.25493/F9DP-WCQ and doi:10.25493/NVS8-XS5) under the terms stated there. The scripts in `tools/`
convert them into `connectome_pack.npz` and `structural_pack.npz`, which are expected in `data/`.

Scripts that start from the rs-fMRI signals (training, statistics, figure 2 from raw signals) need these
files. The outcome measures of the hardware runs can be recomputed without them from the raw measurement
outcomes in `results/hardware/*/raw/` and the test-subject statistics in `hardware/predictions/`.

## Installation and tests

    pip install -e .
    pytest -q

Python 3.10 or later. `tests/test_circuits.py` and the hardware scripts additionally need `qiskit` and
`qiskit-aer`; submission needs `qiskit-ibm-runtime` (tested with qiskit 2.6.2 and qiskit-ibm-runtime 0.52.1)
and an IBM Quantum account.
No script submits a job to a quantum processor unless it is called with `--submit`.

## Licence

Code: MIT (`LICENSE`). Result tables, measurement outcomes and figures: CC BY 4.0
(`LICENSE-RESULTS.md`).

## Citation

See `CITATION.cff`. The reference of the article will be added on publication.
