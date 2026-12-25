"""Analysis of product_control.py: dose in G and product vs periodic controls. Paired Wilcoxon on log MSE with Holm per task; writes data/rev_product_control.csv."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]; RV = ROOT / "data" / "revision"; rows = []
for a in ["single", "entangled2", "entangled3", "prodtanh3", "sumcos3", "ptanh", "tanh", "classical"]:
    for f in RV.glob(f"forecast{'ctl' if a in ('entangled2', 'prodtanh3', 'sumcos3') else ''}_{a}_*.json"):
        for r in json.load(open(f)): rows.append((r["task"], a, r["seed"], r["mse"]))
d = pd.DataFrame(rows, columns=["task", "act", "seed", "mse"]); d["l"] = np.log(d.mse); L = d.pivot_table(index=["task", "seed"], columns="act", values="l")
def holm(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty_like(p); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (len(p) - k) * p[i])); r[i] = run
    return r
out = []
for t in ["mg", "lorenz", "narma10"]:
    X = L.loc[t]; res = []
    for a, b in [("entangled2", "ptanh"), ("entangled3", "ptanh"), ("prodtanh3", "ptanh"), ("sumcos3", "ptanh"), ("prodtanh3", "entangled3"), ("sumcos3", "entangled3"), ("entangled2", "entangled3")]:
        dd = (X[a] - X[b]).values; res.append([t, a, b, len(dd), float(np.exp(dd.mean())), float(stats.wilcoxon(dd).pvalue), float(np.std(X[a], ddof=1)), float(np.std(X[b], ddof=1))])
    ph = holm([r[5] for r in res]); out += [r + [q] for r, q in zip(res, ph)]
o = pd.DataFrame(out, columns=["task", "a", "b", "n", "ratio", "p", "sd_log_a", "sd_log_b", "p_holm"]); o.to_csv(ROOT / "data" / "rev_product_control.csv", index=False)
print(o.round(4).to_string()); m = d.groupby(["task", "act"]).mse.mean().unstack(); print((m * 1e4).round(3).to_string())
