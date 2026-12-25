"""Origin of the two excluded NARMA10 seeds (7 and 12): regenerate, with the generator streams of forecast2.build, the training
trajectory and the ten independent test trajectories of every seed and record whether the NARMA10 recursion
y(t+1)=0.3y(t)+0.05y(t)sum_{i<=9}y(t-i)+1.5u(t-9)u(t)+0.1 stays finite. Exclusion criterion: any non-finite value of the
true series in any of the ten independent trajectories (the target itself is undefined, so every model's error is undefined).
Writes data/rev_narma_divergence.csv."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, warnings
from pathlib import Path
from forecast2 import gen_series
warnings.simplefilter("ignore"); rows = []; k = 2
for seed in [42] + list(range(1, 30)):
    s, u = gen_series("narma10", np.random.default_rng(5000 + 10 * seed + k), 1500)
    bad = []; mx = []
    for j in range(10):
        a, _ = gen_series("narma10", np.random.default_rng(900000 + 1000 * seed + 100 * k + j), 312)
        mx.append(float(np.nanmax(np.abs(a)))) if np.isfinite(a).all() else (mx.append(np.inf), bad.append(j))
    first = [int(np.argmax(~np.isfinite(gen_series("narma10", np.random.default_rng(900000 + 1000 * seed + 100 * k + j), 312)[0]))) for j in bad]
    rows.append(dict(seed=seed, train_finite=bool(np.isfinite(s).all()), train_max=float(np.max(np.abs(s))), n_bad_indep=len(bad), bad_traj=str(bad), first_nonfinite_step=str(first), max_finite_indep=max([m for m in mx if np.isfinite(m)] or [np.nan])))
df = pd.DataFrame(rows); df.to_csv(Path(__file__).resolve().parents[2] / "data" / "rev_narma_divergence.csv", index=False)
print(df[df.n_bad_indep > 0].to_string()); print("train max (all seeds):", df.train_max.min(), df.train_max.max(), "| finite max of indep:", df.max_finite_indep.min(), df.max_finite_indep.max(), "| seeds with problem:", df.seed[df.n_bad_indep > 0].tolist())
