"""Extended GENN-Q runs: ten activations, 200 epochs of final training, and an arm without search.

For each activation, seed and task:
  evolved : same search and same random streams as gennq_corrected.py (its first 60 epochs are identical),
            final training prolonged to 200 epochs
  default : no evolutionary search; all hidden units active, phi = 0.7 and beta = 1 (defaults of the original class)
Usage: python gennq_extended.py <activation> <seed> <out.json>
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gennq_corrected import TASKS, data, evolve, train
ALL = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu", "sine", "ptanh", "pgelu"]


def run(act, seed):
    rows = []
    for k, (task, dims) in enumerate(TASKS.items()):
        parts, h, sg = data(task, seed), dims[1], (1 if dims[3] == "clf" else -1)
        b = evolve(act, dims, parts, seed, task)
        for arm, phi, beta, mask, base in (("evolved", b[0], b[1], b[2:], 777000), ("default", .7, 1., [1] * h, 888000)):
            gen = torch.Generator().manual_seed(base + 10 * seed + k)
            val, test = train(act, dims, parts, [phi], [beta], [mask], 200, gen, keep=True)
            r = dict(activation=act, seed=seed, task=task, arm=arm, phi=phi, beta=beta, mask=list(mask), sparsity=1 - sum(mask) / h)
            for B in (20, 60, 200):
                e = int(np.argmax(val[:B])); r.update({f"val{B}": sg * val[e], f"test{B}": sg * test[e], f"epoch{B}": e + 1})
            rows.append(dict(r, val_curve=val, test_curve=test))
    return rows


if __name__ == "__main__":
    json.dump(run(sys.argv[1], int(sys.argv[2])), open(sys.argv[3], "w"))
