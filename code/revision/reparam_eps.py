"""Exact form of Proposition 2(iii) under Adam: network with genes (beta, phi) versus the fixed-activation network with
W1'=beta W1, b1'=beta b1+phi, learning rate |beta| eta and, for W1 and b1 only, epsilon' = epsilon/|beta|. Cases: beta>0 and beta<0,
with epsilon = 1e-8 (default) and a large epsilon = 1e-3 where neglecting epsilon must matter.
Arms: genes | exact (|beta| eta, eps/|beta|) | no-eps (|beta| eta, eps unchanged) | signed-rate (beta eta, only meaningful for beta<0).
Writes data/rev_reparam_eps.csv; max abs difference of the test curve against the genes arm."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pathlib import Path
from common import TASKS, data, train_rec
dims = TASKS["mg"]; rows = []
for seed in range(5):
    parts = data("mg", seed); mask = [1] * dims[1]; phi = .4
    for beta in (2.3, -2.3, .6):
        ab = abs(beta)
        for eps in (1e-8, 1e-3):
            run = lambda act, **kw: np.array(train_rec(act, dims, parts, phi, beta, mask, 30, torch.Generator().manual_seed(100 + seed), rec=False, eps=eps, **kw)["test"])
            g = run("ptanh")
            kw = dict(w1s=beta, b1s=beta, b1add=phi)
            exact = run("tanh", lr1=1e-3 * ab, eps1=eps / ab, **kw)
            noeps = run("tanh", lr1=1e-3 * ab, **kw)
            signed = run("tanh", lr1=1e-3 * beta, **kw) if beta > 0 else np.full_like(g, np.nan)
            rows.append(dict(seed=seed, beta=beta, eps=eps, d_exact=np.abs(g - exact).max(), d_noeps=np.abs(g - noeps).max(), d_signed=np.abs(g - signed).max() if beta > 0 else np.nan))
df = pd.DataFrame(rows); df.to_csv(Path(__file__).resolve().parents[2] / "data" / "rev_reparam_eps.csv", index=False)
print(df.groupby(["beta", "eps"])[["d_exact", "d_noeps"]].max().to_string())
