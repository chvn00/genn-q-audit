"""Leakage and alignment checks of the NVAR baseline on NARMA10 (reply to the near-zero error of about 1e-20).
Checks, per seed (30 seeds): (1) alignment by construction: the last column of the window is the series value at t and the target is the value at t+1;
(2) causality: changing every value after t leaves the features of row t unchanged; (3) chronology: test rows come after train and validation rows;
(4) negative controls with the same NVAR pipeline: target shifted one step further (needs the unseen input u(t+1)), target shuffled in time, and inputs
shuffled in time; (5) recovery of the generating coefficients (0.3, 0.05, 1.5, 0.1) by ordinary least squares on the raw series.
Writes data/rev_nvar_check.csv."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pathlib import Path
from forecast2 import build, split, nvar_feats, ridge, gen_series, windows, W_
ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42] + list(range(1, 30)); rows = []


def fit_eval(Xa, ya, Xv, yv, Xt, yt, two=True):
    best = (1e9, None)
    for k in (2, 4, 6, 8, 12):
        Fa, Fv = nvar_feats(Xa, k, two), nvar_feats(Xv, k, two)
        for lam in 10. ** np.linspace(-9, 4, 14):
            w = ridge(Fa, ya, lam); m = np.mean((Fv @ w - yv) ** 2)
            if m < best[0]: best = (m, (k, lam, w))
    k, lam, w = best[1]; return float(np.mean((nvar_feats(Xt, k, two) @ w - yt) ** 2)), k


for seed in SEEDS:
    B = build("narma10", seed); (Xa, ya), (Xv, yv), (Xt, yt) = split(B); s, u = B["s"], B["u"]; X, y = B["X"], B["y"]; idx = B["idx"]
    r = dict(seed=seed)
    r["aligned"] = bool(np.allclose(X[:, W_ - 1], s[W_ - 1:len(s) - 1]) and np.allclose(y, s[W_:]) and np.allclose(X[:, 2 * W_ - 1], u[W_ - 1:len(u) - 1]))
    # causality: perturb everything after row i's window and recompute its window features
    i = 100; s2, u2 = s.copy(), u.copy(); s2[i + W_:] += 1.0; u2[i + W_:] += 1.0; X2, _ = windows(s2, u2); r["causal"] = bool(np.allclose(X2[i], X[i]))
    r["chronological"] = bool(idx[0].max() < idx[1].min() and idx[1].max() < idx[2].min())
    r["mse_nvar"], r["k"] = fit_eval(Xa, ya, Xv, yv, Xt, yt)
    # negative control 1: target one step further ahead (depends on the unseen u(t+1))
    n = len(s) - W_ - 1; y2 = s[W_ + 1:]; tr, va, te = idx; m = lambda a: a[a < n]
    r["mse_shift_target"], _ = fit_eval(X[m(tr)], y2[m(tr)], X[m(va)], y2[m(va)], X[m(te)], y2[m(te)])
    # negative control 2: targets shuffled in time inside each partition
    rg = np.random.default_rng(seed); r["mse_shuffled_target"], _ = fit_eval(Xa, rg.permutation(ya), Xv, rg.permutation(yv), Xt, rg.permutation(yt))
    # negative control 3: input sequence shuffled in time (alignment between u and y destroyed)
    Xs = X.copy(); Xs[:, W_:] = Xs[rg.permutation(len(Xs))][:, W_:]
    r["mse_shuffled_input"], _ = fit_eval(Xs[tr], y[tr], Xs[va], y[va], Xs[te], y[te])
    rows.append(r)
# generating coefficients on the raw series
rg = np.random.default_rng(1); yy, uu = gen_series("narma10", rg, 1500); t = np.arange(10, len(yy) - 1)
F = np.c_[np.ones(len(t)), yy[t], yy[t] * np.array([yy[tt - 9:tt + 1].sum() for tt in t]), uu[t - 9] * uu[t]]; c = np.linalg.lstsq(F, yy[t + 1], rcond=None)[0]
df = pd.DataFrame(rows); df.to_csv(ROOT / "data" / "rev_nvar_check.csv", index=False)
print(df[["aligned", "causal", "chronological"]].all().to_dict()); print(df[["mse_nvar", "mse_shift_target", "mse_shuffled_target", "mse_shuffled_input"]].describe().T[["min", "50%", "max"]])
print("OLS coefficients [const, y(t), y(t)*sum y(t-9..t), u(t-9)u(t)] =", np.round(c, 6), "(true: 0.1, 0.3, 0.05, 1.5)"); print("k selected:", df.k.value_counts().to_dict())
