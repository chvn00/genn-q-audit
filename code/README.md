# Code

`revision/` holds the additional experiments (30 seeds each; results in `../data/revision/`):

| Script | Purpose |
|---|---|
| `common.py` | Shared partitions, seeds, training loop and statistics helpers |
| `reparam.py` | Reparametrization test (Proposition 2): plain, scaled initialization, scaled learning rate, genes, equivalent network |
| `vqc_factorial.py` | 2 × 2 factorial design of the two VQC corrections |
| `cartpole.py` | Closed-loop CartPole: 18 conditions, rule and 10 activations |
| `ablation.py` | Search ablation: params, mask, joint, random, single-objective |
| `forecast.py` | Mackey-Glass, Lorenz and NARMA10 on a single trajectory, with persistence and linear AR baselines (first version) |
| `forecast2.py`, `analysis_forecast2.py` | Forecasting with a new trajectory per seed, 10 independent test trajectories, shifted dynamics, product and mean-of-cosine controls, quadratic MLP, NVAR and ESN |
| `product_control.py`, `product_analysis.py` | Product and mean-of-cosine controls on the single trajectory (exploratory, first version) |
| `timing.py` | Closed form vs state-vector simulation, and cost of the activations |
| `run_revision.py` | Runs everything; skips finished files |
| `analysis_revision.py` | Tables, statistics (TOST, Holm, bootstrap) and figures; `-v` prints every number |


`corrected/` produces every result of the manuscript. `original/` holds the audited scripts, unchanged, as evidence for the defects in Table 4.

| Corrected script | Purpose |
|---|---|
| `activations.py` | Closed forms of all activations; run it to compare them with Qiskit circuits |
| `gennq_corrected.py` | GENN-Q with train / validation / test: `python gennq_corrected.py <activation> <seed> <out.json>` |
| `vqc_corrected.py` | VQC experiments: `python vqc_corrected.py <seed> <out.json>`; `check_circuits()` compares with PennyLane |
| `gennq_extended.py` | Ten activations (with `sine`, `ptanh`, `pgelu`), 200 epochs, and the ablation without search |
| `vqc_scale.py` | Sweep of the encoding range |
| `xai_gennq.py`, `xai_vqc.py` | Exact Shapley values, integrated gradients, fidelity, randomized weights, known rule, hidden units; VQC by component and measurement family |
| `run_all.py` | All 30 seeds (about 3 h on 2 CPU cores, 50 min of them for the explanations); skips finished files |
| `analysis_xai.py` | Everything: explainability tables and figures, after running `analysis_extended.py` and `analysis.py`; `-v` prints all numbers |
| `analysis_extended.py` | Tables, statistics and figures of the performance results |
| `analysis.py` | Budgets of 20 and 60 epochs and VQC |

```
pip install -r corrected/requirements.txt
cd corrected && python run_all.py && python analysis_xai.py -v
```

Activation names: `classical` (quantum-inspired, Eq. 4), `single` (Eq. 5), `entangled2`, `entangled3`, `relu`, `tanh`, `gelu`.
Results can differ in the last digits on another CPU or PyTorch version.

Defects in `original/`: D1 and D3 in `fina_ia_20252.py`; D4 in `Final_IA_20252.py`; D2 in both; D5-D8 in the `gennq_*.py` scripts.
`gennq_standard_acts.py` run on its own gives the values of Table 5 (`data/original_logs/results_gennq_<act>.csv`). The worker `seed_sweep_worker_stdact.py` draws one extra random number per task and therefore gives other values from the second task onward.
| product_control.py / product_analysis.py | Product vs. periodic controls (G=2, prodtanh3, sumcos3) and analysis with Holm correction → data/rev_product_control.csv |
