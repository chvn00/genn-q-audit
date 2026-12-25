"""Analysis of forecast2.py (independent trajectories, stronger baselines). Writes data/rev_fc2_*.csv and figures/rev_forecast.png.
Confirmatory family F1 (12 contrasts, Holm over all): entangled3 against ptanh, qmlp, nvar and esn on the independent-trajectory MSE of each system.
Everything else (product controls, within-trajectory test, shifted dynamics, spread over seeds, multi-step) is exploratory, Holm within its own family.
Ratios are geometric means of paired MSE ratios (arm / reference) with 95% bootstrap intervals; p values are Wilcoxon signed-rank on log MSE."""
import sys, os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]; RV = ROOT / "data" / "revision"; D = ROOT / "data"; FIG = ROOT / "figures"
SEEDS = [42] + list(range(1, 30)); TASKS = ["mg", "lorenz", "narma10"]
NN = ["entangled3", "entangled2", "prodtanh3", "sumcos3", "classical", "single", "ptanh", "tanh", "qmlp"]; BL = ["persistence", "linear_ar", "nvar", "esn"]
rows = []
for a in NN:
    for s in SEEDS:
        for r in json.load(open(RV / f"fc2_{a}_{s}.json")): rows.append(dict(r, arm=a))
for s in SEEDS:
    b = json.load(open(RV / f"fc2_baselines_{s}.json"))
    for t in TASKS:
        for k, r in b[t].items(): rows.append(dict(r, arm=k, task=t, seed=s))
df = pd.DataFrame(rows); df.drop(columns=["multistep"]).to_csv(D / "rev_fc2_raw.csv", index=False)
V = "-v" in sys.argv; rng = np.random.default_rng(7); pd.set_option("display.width", 250, "display.max_rows", 500)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); r = np.empty_like(p); m = len(p); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * p[i])); r[i] = run
    return r


def contrast(task, a, b, col):
    A = df[(df.task == task) & (df.arm == a)].set_index("seed")[col]; B = df[(df.task == task) & (df.arm == b)].set_index("seed")[col]
    ok = [q for q in SEEDS if np.isfinite(A.loc[q]) and np.isfinite(B.loc[q])]  # NARMA10 independent trajectories can diverge: paired complete seeds only
    d = (np.log(A.loc[ok].clip(lower=1e-30)) - np.log(B.loc[ok].clip(lower=1e-30))).values; bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
    return dict(task=task, a=a, b=b, metric=col, ratio=float(np.exp(d.mean())), lo=float(np.exp(np.percentile(bs, 2.5))), hi=float(np.exp(np.percentile(bs, 97.5))), p=p, n=len(ok), sd_a=float(np.std(np.log(A.loc[ok].clip(lower=1e-30)), ddof=1)), sd_b=float(np.std(np.log(B.loc[ok].clip(lower=1e-30)), ddof=1)))


# summary: geometric mean MSE per arm and set, time and parameters
S = []
for t in TASKS:
    for a in NN + BL:
        g = df[(df.task == t) & (df.arm == a)]; r = dict(task=t, arm=a, n=len(g))
        for c in ("mse", "indep_mse", "shift_mse"):
            if c in g and g[c].notna().any(): r[c] = float(np.exp(np.log(g[c].clip(lower=1e-30)).mean()))
        for c in ("time_s", "params", "configs"):
            if c in g and g[c].notna().any(): r[c] = float(g[c].mean())
        S.append(r)
S = pd.DataFrame(S); S.to_csv(D / "rev_fc2_summary.csv", index=False)
# confirmatory family
F1 = pd.DataFrame([contrast(t, "entangled3", b, "indep_mse") for t in TASKS for b in ("ptanh", "qmlp", "nvar", "esn")]); F1["p_holm"] = holm(F1.p); F1["family"] = "confirmatory"
# exploratory families, Holm within each family and system
ex = []
fam = {"product": [("entangled2", "ptanh"), ("entangled3", "ptanh"), ("prodtanh3", "ptanh"), ("sumcos3", "ptanh"), ("prodtanh3", "entangled3"), ("sumcos3", "entangled3"), ("entangled2", "entangled3")],
       "family_vs_ptanh": [("classical", "ptanh"), ("single", "ptanh"), ("tanh", "ptanh")]}
for f, prs in fam.items():
    for t in TASKS:
        g = pd.DataFrame([contrast(t, a, b, "indep_mse") for a, b in prs]); g["p_holm"] = holm(g.p); g["family"] = f; ex.append(g)
for t in TASKS:
    g = pd.DataFrame([contrast(t, "entangled3", b, "mse") for b in ("ptanh", "qmlp", "nvar", "esn")]); g["p_holm"] = holm(g.p); g["family"] = "within_trajectory"; ex.append(g)
for t in ("lorenz", "mg"):
    g = pd.DataFrame([contrast(t, "entangled3", b, "shift_mse") for b in ("ptanh", "qmlp", "nvar", "esn")]); g["p_holm"] = holm(g.p); g["family"] = "shifted_dynamics"; ex.append(g)
T = pd.concat([F1] + ex); T.to_csv(D / "rev_fc2_tests.csv", index=False)
# spread over seeds (Brown-Forsythe) of independent MSE, entangled3 against the others, exploratory
SP = []
for t in TASKS:
    A = np.log(df[(df.task == t) & (df.arm == "entangled3")].set_index("seed").loc[SEEDS, "indep_mse"].dropna().values); ps = []
    for b in ("ptanh", "prodtanh3", "sumcos3", "qmlp", "nvar", "esn"):
        B = np.log(df[(df.task == t) & (df.arm == b)].set_index("seed").loc[SEEDS, "indep_mse"].dropna().clip(lower=1e-30).values)
        bs = [np.std(rng.choice(A, len(A)), ddof=1) / np.std(rng.choice(B, len(B)), ddof=1) for _ in range(4000)]
        SP.append(dict(task=t, b=b, sd_ratio=float(np.std(A, ddof=1) / np.std(B, ddof=1)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float(stats.levene(A, B, center="median").pvalue)))
SP = pd.DataFrame(SP); SP["p_holm"] = SP.groupby("task").p.transform(lambda p: holm(p)); SP.to_csv(D / "rev_fc2_spread.csv", index=False)
# multi-step
MS = {}
for a in NN:
    for t in TASKS:
        MS[(a, t)] = np.mean([[r["multistep"] for r in json.load(open(RV / f"fc2_{a}_{s}.json")) if r["task"] == t][0] for s in SEEDS], 0)
for a in BL:
    for t in TASKS:
        MS[(a, t)] = np.mean([json.load(open(RV / f"fc2_baselines_{s}.json"))[t][a]["multistep"] for s in SEEDS], 0)
pd.DataFrame([dict(arm=a, task=t, **{f"h{h + 1}": v for h, v in enumerate(MS[(a, t)])}) for (a, t) in MS]).to_csv(D / "rev_fc2_multistep.csv", index=False)
if V:
    print(S.round(8).to_string()); print(T.round(5).to_string()); print(SP.round(4).to_string())
# figure
COL = dict(entangled3="#56B4E9", ptanh="#000000", qmlp="#E69F00", nvar="#D55E00", esn="#009E73", linear_ar="#999999", persistence="#CCCCCC")
NAME = dict(entangled3="Entangled $G$=3", ptanh="tanh (genes)", qmlp="Quadratic MLP", nvar="NVAR", esn="ESN", linear_ar="Linear AR", persistence="Persistence")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6)); ttl = dict(mg="Mackey-Glass", lorenz="Lorenz $x$", narma10="NARMA10")
for i, t in enumerate(TASKS):
    for a in COL: ax[i].plot(range(1, 21), np.minimum(MS[(a, t)], 10.0), color=COL[a], lw=1.4, ls="--" if a in BL else "-", label=NAME[a])
    ax[i].set_yscale("log"); ax[i].set_ylim(1e-11 if t == "narma10" else 1e-4, 20); ax[i].set_xlabel("Horizon (steps)"); ax[i].set_title(ttl[t], loc="left", fontsize=8)
ax[0].set_ylabel("RMSE (scaled units)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=7, loc="upper center", fontsize=7, bbox_to_anchor=(.5, 1.06), columnspacing=1)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(FIG / "rev_forecast.png", bbox_inches="tight"); plt.close(fig)
print("done", len(df))
