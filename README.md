# GENN-Q audit: code and data

Reproducibility package of the article *Beyond Accuracy: Auditing Quantum-Inspired Neural Networks and the Gains of a Closed-Form Entangled Activation*.

**Authors:** Cesar Hernando Valencia Niño, Zully Alexandra Mora Pérez, Kelly Johana Niño (Universidad Santo Tomás, Bucaramanga, Colombia).

## Overview

GENN-Q is a one-hidden-layer network whose activation parameters and binary sparsity mask are co-evolved with NSGA-II. A companion variational quantum classifier (VQC) is studied alongside it. This repository contains the audited original scripts, the corrected implementation, all per-seed results, the automated tests and the scripts that rebuild the tables and figures.

All quantum circuits are simulated. No quantum hardware was used.

## Repository structure

| Path | Content |
|---|---|
| `code/original/` | The audited scripts, unchanged (SHA-256 in `code/original/SHA256SUMS`). They contain the defects listed in `DEFECTS.md` and are kept as evidence |
| `code/corrected/` | Corrected implementation of the main experiments (30 seeds) |
| `code/revision/` | Additional experiments: reparameterization, VQC factorial design, closed-loop CartPole, search ablation, forecasting, timing and explainability checks |
| `data/seed_results/`, `data/revision/` | Per-seed results (JSON) |
| `data/*.csv`, `data/table_*.tex` | Tables generated from the JSON files |
| `data/original_logs/` | Logs and CSV files produced by the original scripts |
| `figures/` | Figures written by the analysis scripts |
| `tests/` | Automated tests (`pytest`) |

The original scripts and their logs contain comments and messages in Spanish. They are not translated so that they remain identical to what was audited. Some of them also contain local file paths that must be edited before they can be run.

## Installation

Python 3.13, CPU only.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

## Reproducing the results

```bash
bash reproduce.sh --tables   # tests, then tables and figures from the stored results
bash reproduce.sh            # tests, experiments, tables and figures
```

Experiments skip any seed whose result file already exists, so an interrupted run can be resumed. To recompute an experiment from scratch, delete its JSON files first. A full recomputation takes several hours on two CPU cores. Results can differ in the last digits on another CPU or library version.

See `code/README.md` for the purpose of each script and `data/README.md` for the data files.

## Data

No external download is needed. Iris and Breast Cancer Wisconsin ship with scikit-learn, CartPole episodes are generated with Gymnasium, and the time series are computed by the code.

## Citation

See `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). Data and figures: CC BY 4.0.
