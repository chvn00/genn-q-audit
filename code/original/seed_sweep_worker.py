"""
Isolated single-(tag, seed) worker for the multi-seed replication sweep.

Runs the exact matched-budget protocol used to generate the paper's headline
3-way comparison (pop_size=10, ngen=5, train_epochs=10, final eval epochs=20)
for all three benchmark tasks (iris, mg, cartpole_bc), under one activation
variant and one random seed. Each invocation is a fresh Python process
(required: DEAP's creator.create() is not safe to call twice in one
interpreter, which module-level re-import/reload would trigger).

Usage:
    python3 seed_sweep_worker.py <tag> <modname> <seed> <outfile.json>

tag      : "classical" | "single_qubit" | "multiqubit_g2"
modname  : "gennq_benchmarks_mac" | "gennq_true_quantum" | "gennq_multiqubit"
seed     : integer RNG seed
outfile  : path to write the JSON result to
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
    tag, modname, seed_str, outfile = sys.argv[1:5]
    seed = int(seed_str)

    mod = importlib.import_module(modname)
    mod.random.seed(seed)
    mod.np.random.seed(seed)
    mod.torch.manual_seed(seed)

    results = []
    for task_name, (in_dim, hidden, out_dim, task) in TASK_SPECS.items():
        t0 = time.time()

        def model_fn(i, h, o, t):
            return mod.GENNQNet(i, h, o, t)

        def data_fn(task_name=task_name):
            return mod.get_data_by_task(task_name)

        tb = mod.make_toolbox(model_fn, data_fn, task, in_dim, hidden, out_dim,
                               train_epochs=10, pop_size=10, cxpb=0.8, mutpb=0.25,
                               ngen=5, batch=64)
        pop, hof = mod.run_evolution(tb)
        best = min(pop, key=lambda ind: ind.fitness.values[0])
        phi, beta = best[0], best[1]
        mask = np.array(best[2:], dtype=np.float32)

        task_type, metric_value, sparsity, final_phi, final_beta, model, val_loader = mod.final_eval(
            task_name, phi, beta, mask, in_dim, hidden, out_dim, task, epochs=20
        )

        # Replicate the exact RNG-consumption footprint of the original paired
        # prediction-extraction protocol (paired_preds_gen_code.py): iterating
        # a DataLoader -- even with shuffle=False, num_workers=0 -- draws one
        # entropy value from the global torch RNG to seed its internal
        # `_base_seed` on every __iter__() call. Skipping this step desyncs
        # the RNG stream from the established protocol for every task after
        # the first. The predictions themselves are discarded; only the RNG
        # side effect matters here.
        model.eval()
        with torch.no_grad():
            for xb, yb in val_loader:
                _ = model(xb)

        results.append(dict(
            tag=tag, modname=modname, seed=seed, task_name=task_name,
            task_type=task_type, metric_value=float(metric_value),
            sparsity=float(sparsity), phi=float(final_phi), beta=float(final_beta),
            elapsed_s=time.time() - t0,
        ))

    with open(outfile, "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
