"""Adjustment 1. Representational capacity vs optimisation for activations with genes.
For f(beta z + phi) with z = W1 x + b1 (f = tanh, GELU, sin) the genes can be absorbed into the first layer:
W1' = beta W1, b1' = beta b1 + phi (Proposition 2). Under Adam, which is invariant to the scale of each
parameter's gradient (up to eps), training the reparameterised network is equivalent to training the fixed
activation with initial weights scaled by beta, bias shifted by phi, and learning rate of W1, b1 multiplied by beta.
Arms per seed and task (mg, cartpole_bc), for each pair (control with genes -> fixed activation):
  genes  : f(beta* z + phi*) with the evolved genes and mask of ext_<control>_<seed> (must reproduce it)
  equiv  : fixed f, init W1 x beta*, b1 x beta* + phi*, lr(W1, b1) x beta*   (should coincide with 'genes')
  init   : fixed f, init scaled only
  rate   : fixed f, learning rate scaled only
  plain  : fixed f, same mask and initial draws, nothing scaled
Plus diagnostics (gradient norm of W1, saturation, pre-activation spread) for the evolved and default arms of
classical, single, entangled3, tanh and the three controls.
Usage: python reparam.py <seed> <out.json>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, json, numpy as np, torch
from common import TASKS, data, ext, train_rec
PAIRS = {"ptanh": "tanh", "pgelu": "gelu", "sine": "fsin"}; DIAG = ["classical", "single", "entangled3", "tanh", "gelu", "ptanh", "pgelu", "sine"]


def run(seed):
    out = []
    for task in ("mg", "cartpole_bc"):
        k = list(TASKS).index(task); dims = TASKS[task]; parts = data(task, seed)
        for ctrl, fixed in PAIRS.items():
            r = ext(ctrl, seed)[task, "evolved"]; ph, be, mk = r["phi"], r["beta"], r["mask"]
            for arm, a, kw in (("genes", ctrl, {}), ("equiv", fixed, dict(w1s=be, b1s=be, b1add=ph, lr1=1e-3 * be)),
                               ("init", fixed, dict(w1s=be, b1s=be, b1add=ph)), ("rate", fixed, dict(lr1=1e-3 * be)), ("plain", fixed, {})):
                gen = torch.Generator().manual_seed(777000 + 10 * seed + k)
                d = train_rec(a, dims, parts, ph, be, mk, 200, gen, **kw)
                if arm == "genes": d["reproduces_ext"] = float(np.abs(np.array(d["test"]) - np.array(r["test_curve"])).max())
                out.append(dict(seed=seed, task=task, pair=ctrl, arm=arm, beta=be, phi=ph, **d))
        for act in DIAG:
            for arm, base in (("evolved", 777000), ("default", 888000)):
                r = ext(act, seed)[task, arm]; gen = torch.Generator().manual_seed(base + 10 * seed + k)
                d = train_rec(act, dims, parts, r["phi"], r["beta"], r["mask"], 200, gen)
                d["reproduces_ext"] = float(np.abs(np.array(d["test"]) - np.array(r["test_curve"])).max())
                out.append(dict(seed=seed, task=task, pair="diag", act=act, arm=arm, beta=r["beta"], phi=r["phi"], **d))
    return out


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
