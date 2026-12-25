#!/usr/bin/env bash
# Regenerates everything from the code: tests, experiments (skipped when the result file exists), tables and figures.
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests
if [ "${1:-}" != "--tables" ]; then
  (cd code/corrected && WORKERS=${WORKERS:-2} python -B run_all.py)
  (cd code/revision && WORKERS=${WORKERS:-2} python -B run_revision.py)
fi
(cd code/corrected && python -B analysis_xai.py)       # also runs analysis.py and analysis_extended.py
(cd code/revision && python -B analysis_revision.py)
(cd code/revision && python -B product_analysis.py && python -B analysis_forecast2.py && python -B equivalence_forecast.py && python -B active_params.py && python -B nvar_check.py && python -B narma_divergence.py && python -B reparam_eps.py)   # product controls (single trajectory) and forecasting with independent trajectories
echo "Tables in data/, figures in figures/"
