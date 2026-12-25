# Defects found in `code/original/` and their corrections

| ID | Where | What it did | Correction | Guard |
|---|---|---|---|---|
| D1 | `fina_ia_20252.py` (gradient arm) | Circuit and readout parameters were plain NumPy arrays, which PennyLane treats as non-trainable: Adam returned them unchanged and the "trained" VQC was the best of five random initializations | Parameters are trainable tensors; mean absolute update reported | `tests/test_training.py::test_vqc_parameters_move_only_with_corrected_optimizer` |
| D2 | `fina_ia_20252.py`, `Final_IA_20252.py` | Angle encoding `pi z` on standardized principal components up to 13.4 in magnitude: angles wrapped several times around the circle | Components divided by their largest training magnitude (scaled arm); sweep of the range | `code/corrected/vqc_scale.py` |
| D3 | `fina_ia_20252.py` | Restarts selected on a subset of the training data | Selection on a separate validation partition | `tests/test_protocol.py::test_vqc_selection_never_sees_test_labels` |
| D4 | `Final_IA_20252.py` | NSGA-II fitness: readout fitted and scored on the test partition | Readout fitted on training, scored on validation | same |
| D5 | `gennq_*.py` | GENN-Q selection and evaluation on the same partition | Train / validation / test | `tests/test_protocol.py::test_partitions_are_disjoint_and_cover_the_data` |
| D6 | `gennq_*.py` | Scalers fitted on all data | Fitted on training only | `tests/test_protocol.py::test_scaling_uses_training_partition_only` |
| D7 | `gennq_*.py`, `seed_sweep_*` | One random stream shared by data, initialization and search | Independent streams | `tests/test_protocol.py::test_data_split_depends_only_on_seed`, `test_training_is_reproducible_and_streams_are_independent` |
| D8 | `gennq_*.py` | Mutation probability 0.25 declared but never used | Description corrected; operators kept as run | — |

Further corrections of the description (not of the code): the classical activation is `cos^2(phi) tanh(x) + sin^2(phi) sin(beta x)`; the single-qubit one is `cos(2 phi + beta x)`; the multi-qubit block has the closed form `<Z_i> = prod_{j<=i} cos(theta_j)` (`tests/test_circuits.py`).
