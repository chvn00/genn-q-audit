"""Seed-to-seed stability of the one-step forecast error: Brown-Forsythe test on log MSE, entangled G=3 vs each other network (Holm per task), bootstrap CI of the SD ratio. Writes data/rev_stability.csv."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]; RV = ROOT / "data" / "revision"
rows = []
for a in ["classical", "single", "entangled3", "ptanh", "tanh"]:
    for s in range(30):
        f = sorted(RV.glob(f"forecast_{a}_*.json"))
        break
    for f in sorted(RV.glob(f"forecast_{a}_*.json")):
        for r in json.load(open(f)): rows.append((r["task"], a, r["seed"], r["mse"]))
d = pd.DataFrame(rows, columns=["task", "activation", "seed", "mse"]); d["lmse"] = np.log(d.mse)
rng = np.random.default_rng(0); out = []
def holm(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty_like(p); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (len(p) - k) * p[i])); r[i] = run
    return r
for t, g in d.groupby("task"):
    x = g[g.activation == "entangled3"].lmse.values; res = []
    for a in ["classical", "single", "ptanh", "tanh"]:
        y = g[g.activation == a].lmse.values
        p = stats.levene(x, y, center="median").pvalue
        bs = [np.std(rng.choice(x, 30), ddof=1) / np.std(rng.choice(y, 30), ddof=1) for _ in range(5000)]
        res.append([t, a, len(x), np.std(x, ddof=1), np.std(y, ddof=1), np.std(x, ddof=1) / np.std(y, ddof=1), *np.percentile(bs, [2.5, 97.5]), p])
    ph = holm([r[-1] for r in res])
    for r, q in zip(res, ph): out.append(r + [q])
o = pd.DataFrame(out, columns=["task", "versus", "n", "sd_log_ent3", "sd_log_other", "sd_ratio", "lo", "hi", "p", "p_holm"])
o.to_csv(ROOT / "data" / "rev_stability.csv", index=False); print(o.round(3).to_string())
