# Data

No external download is needed: Iris and Breast Cancer Wisconsin come with scikit-learn, CartPole episodes are generated with Gymnasium, and Mackey-Glass is computed in `code/corrected/gennq_corrected.py`.

- `seed_results/`: raw output, one JSON per run (`gennq_<activation>_<seed>.json` with per-epoch curves; `vqc_<seed>.json`; `ext_<activation>_<seed>.json`: 200 epochs and ablation; `scale_<seed>.json`: encoding range; `xai_gennq_<seed>.json`, `xai_vqc_<seed>.json`: explanations)
- `gennq_corrected_all_runs.csv` (630 rows), `vqc_corrected_all_runs.csv`: the same results as tables
- `gennq_summary.csv`, `gennq_pairwise.csv`, `vqc_summary.csv`: means, tests and bootstrap intervals
- `gennq_extended_*.csv`, `gennq_ablation.csv`, `vqc_scale_*.csv`: extended experiments
- `xai_quality.csv` (Table 13), `xai_cartpole.csv` (Table 14) with its tests, `xai_vqc.csv` (Table 15), `xai_units.csv`, `xai_block_*.csv`, `xai_classical_mixture.csv`: explainability
- `table_gennq_20/60/200.tex`, `table_ablation.tex`: bodies of Tables 8, 9, 10 and 12
- `original_logs/`: logs and CSV files of the original runs

Partitions: Iris 90/30/30 (random, by seed); Mackey-Glass 892/298/298 (sequential); CartPole 7200/2400/2400 (36/12/12 episodes); Breast Cancer 278/120/171 (stratified, by seed). Scalers and PCA are fitted on training data only.
