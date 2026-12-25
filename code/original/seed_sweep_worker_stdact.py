"""
Isolated single-(activation, seed) worker for the standard-activation
baseline sweep (ReLU / tanh / GELU), mirroring seed_sweep_worker.py exactly
in protocol: same matched-budget GA search (pop_size=10, ngen=5,
train_epochs=10, final eval epochs=20), same three benchmark tasks, same
per-task RNG-consumption footprint (an extra inference pass over each val
loader, replicating the incidental DataLoader RNG draw documented in
seed_sweep_worker.py so behavior is consistent with the rest of this sweep
family). Each invocation is a fresh Python process (DEAP's creator.create()
is not safe to call twice in one interpreter).

Usage:
    python3 seed_sweep_worker_stdact.py <activation> <seed> <outfile.json>

activation : "relu" | "tanh" | "gelu"
seed       : integer RNG seed
outfile    : path to write the JSON result to
"""
import sys
import time
import json
import importlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

TASK_SPECS = {
    "iris": (4, 16, 3, "classification"),
    "mg": (12, 32, 1, "regression"),
    "cartpole_bc": (4, 24, 2, "classification"),
}


def main():
    activation, seed_str, outfile = sys.argv[1:4]
    seed = int(seed_str)

    mod = importlib.import_module("gennq_standard_acts")
    mod.random.seed(seed)
    mod.np.random.seed(seed)
    mod.torch.manual_seed(seed)

    results = []
    for task_name, (in_dim, hidden, out_dim, task) in TASK_SPECS.items():
        t0 = time.time()

        def model_fn(i, h, o, t, activation=activation):
            return mod.GENNQNetStandard(i, h, o, t, activation=activation)

        def data_fn(task_name=task_name):
            return mod.get_data_by_task(task_name)

        tb = mod.make_toolbox(model_fn, data_fn, task, in_dim, hidden, out_dim,
                               train_epochs=10, pop_size=10, cxpb=0.8, mutpb=0.25,
                               ngen=5, batch=64)
        pop, hof = mod.run_evolution(tb)
        best = min(pop, key=lambda ind: ind.fitness.values[0])
        mask = np.array(best[:], dtype=np.float32)

        task_type, metric_value, sparsity, model, val_loader = mod.final_eval(
            task_name, mask, in_dim, hidden, out_dim, task, activation, epochs=20
        )

        # Same incidental RNG-consumption footprint as seed_sweep_worker.py's
        # protocol (see that file's comment): keeps this sweep's per-task RNG
        # stream handling consistent with the classical/single-qubit/multi-
        # qubit sweep it will be merged with.
        model.eval()
        with torch.no_grad():
            for xb, yb in val_loader:
                _ = model(xb)

        results.append(dict(
            tag=activation, modname="gennq_standard_acts", seed=seed, task_name=task_name,
            task_type=task_type, metric_value=float(metric_value),
            sparsity=float(sparsity), elapsed_s=time.time() - t0,
        ))

    with open(outfile, "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
