"""Tables, statistics and figures of the revision (data/revision/*.json). -v prints every number used in the text."""
import sys, os, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corrected"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]; FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False})
ALL = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu", "sine", "ptanh", "pgelu"]; PER = ["classical", "single", "entangled2", "entangled3", "sine"]; NON = ["relu", "tanh", "gelu", "ptanh", "pgelu"]
NAME = dict(classical="Q-inspired", single="Single-qubit", entangled2="Ent. $G$=2", entangled3="Ent. $G$=3", relu="ReLU", tanh="tanh", gelu="GELU", sine="Sine (genes)", ptanh="tanh (genes)", pgelu="GELU (genes)")
COL = dict(classical="#0072B2", single="#D55E00", entangled2="#009E73", entangled3="#56B4E9", relu="#999999", tanh="#555555", gelu="#BBBBBB", sine="#CC79A7", ptanh="#000000", pgelu="#7F7F7F")


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); r = np.empty_like(p); m = len(p); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (m - k) * p[i])); r[i] = run
    return r.tolist()


def wil(d):
    d = np.asarray(d, float); return 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
D = ROOT / "data"; RV = D / "revision"; RS = D / "seed_results"; V = "-v" in sys.argv
SEEDS = [42] + list(range(1, 30)); pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
out = {}


def tost(d, margin, alpha=.05):
    """Paired TOST on differences d with symmetric margin; t-based and Wilcoxon-based p, 90% CI, dz with bootstrap CI."""
    d = np.asarray(d, float); n = len(d); m, s = d.mean(), d.std(ddof=1); se = s / np.sqrt(n)
    pl = stats.t.sf((m + margin) / se, n - 1); pu = stats.t.cdf((m - margin) / se, n - 1); q = stats.t.ppf(.95, n - 1)
    wl = stats.wilcoxon(d + margin, alternative="greater").pvalue; wu = stats.wilcoxon(d - margin, alternative="less").pvalue
    rng = np.random.default_rng(0); B = rng.choice(d, (10000, n)); dzb = B.mean(1) / B.std(1, ddof=1)
    return dict(n=n, mean=m, ci90_lo=m - q * se, ci90_hi=m + q * se, p_tost=max(pl, pu), p_tost_wilcoxon=max(wl, wu), dz=m / s if s > 0 else np.nan,
                dz_lo=np.nanpercentile(dzb, 2.5), dz_hi=np.nanpercentile(dzb, 97.5), margin=margin)


# ---------- equivalence (adjustment 2)
vq = {s: json.load(open(RS / f"vqc_{s}.json"))["results"] for s in SEEDS}
E = []
for a, b in (("grad_scaled", "svm4"), ("grad_scaled", "lr4"), ("nsga_scaled", "svm4")):
    d = [vq[s][a]["acc"] - vq[s][b]["acc"] for s in SEEDS]
    for mg in (.01, .02, .03): E.append(dict(family="vqc", a=a, b=b, budget=None, primary=mg == .02, **tost(d, mg)))
ext = {(a, s): {(r["task"], r["arm"]): r for r in json.load(open(RS / f"ext_{a}_{s}.json"))} for a in ["classical", "single", "entangled2", "entangled3", "sine", "ptanh", "pgelu", "tanh", "gelu"] for s in SEEDS}
for B in (20, 60, 200):
    for a in ("classical", "single", "entangled2", "entangled3", "sine"):
        for b in ("ptanh", "pgelu"):
            d = [np.log(ext[a, s]["mg", "evolved"][f"test{B}"] / ext[b, s]["mg", "evolved"][f"test{B}"]) for s in SEEDS]
            for mg in (1.05, 1.10, 1.20): E.append(dict(family="mg", a=a, b=b, budget=B, primary=mg == 1.10, **tost(d, np.log(mg))))
E = pd.DataFrame(E)
for fam in ("vqc", "mg"):
    for mg in E[E.family == fam].margin.unique():
        k = (E.family == fam) & (E.margin == mg); E.loc[k, "p_holm"] = holm(E.loc[k, "p_tost"].tolist())
E["equivalent"] = E.p_holm < .05; E["inconclusive"] = ~E.equivalent; E.to_csv(D / "rev_equivalence.csv", index=False); out["E"] = E

# ---------- 2x2 factorial (adjustment 5)
F = pd.DataFrame([r for s in SEEDS for r in json.load(open(RV / f"factorial_{s}.json"))])
P = F.pivot_table(index="seed", columns=["encoding", "optimizer"], values="acc")
c1, c2, c3, c4 = P["original", "original"], P["original", "corrected"], P["scaled", "original"], P["scaled", "corrected"]
eff = dict(optimizer=((c2 - c1) + (c4 - c3)) / 2, encoding=((c3 - c1) + (c4 - c2)) / 2, interaction=(c4 - c3) - (c2 - c1))
FE = pd.DataFrame([dict(effect=k, mean=v.mean(), sd=v.std(ddof=1), lo=np.percentile(np.random.default_rng(1).choice(v.values, (10000, 30)).mean(1), 2.5),
                        hi=np.percentile(np.random.default_rng(1).choice(v.values, (10000, 30)).mean(1), 97.5), dz=v.mean() / v.std(ddof=1), p=stats.wilcoxon(v).pvalue) for k, v in eff.items()])
FE["p_holm"] = holm(FE.p.tolist()); FE.to_csv(D / "rev_factorial_effects.csv", index=False)
FS = F.groupby(["encoding", "optimizer"]).agg(acc=("acc", "mean"), sd=("acc", "std"), f1=("f1", "mean"), update=("mean_abs_update", "mean"), max_update=("max_abs_update", "max"), constant=("constant", "mean")).reset_index()
FS.to_csv(D / "rev_factorial.csv", index=False); out["FS"], out["FE"] = FS, FE
# consistency with the first runs
chk = max(abs(P["original", "corrected"][s] - vq[s]["grad_original"]["acc"]) + abs(P["scaled", "corrected"][s] - vq[s]["grad_scaled"]["acc"]) for s in SEEDS); out["factorial_check"] = chk

# ---------- closed loop (adjustment 3)
CP = {s: json.load(open(RV / f"cartpole_{s}.json")) for s in SEEDS}; out["gym_check"] = CP[1]["gym_check"]
CONDS = list(CP[1]["rule"]); PERT = [c for c in CONDS if c != "nominal_1"]
rows = []
for s in SEEDS:
    for a in ALL + ["rule"]:
        cl = CP[s]["rule"] if a == "rule" else CP[s]["nets"][a]["closed"]
        for c in CONDS:
            v = np.array(cl[c]); rows.append(dict(seed=s, activation=a, cond=c, kind=c.rsplit("_", 1)[0], level=float(c.rsplit("_", 1)[1]), mean_steps=v.mean(), median_steps=np.median(v), success=(v >= 500).mean(), failure=(v < 500).mean()))
CL = pd.DataFrame(rows); CL.to_csv(D / "rev_closed_loop_raw.csv", index=False)
CS = CL.groupby(["activation", "cond"]).agg(mean_steps=("mean_steps", "mean"), median_steps=("median_steps", "median"), success=("success", "mean"), success_sd=("success", "std")).reset_index(); CS.to_csv(D / "rev_closed_loop.csv", index=False)
rob = CL[CL.cond.isin(PERT)].groupby(["seed", "activation"]).success.mean().unstack(); nom = CL[CL.cond == "nominal_1"].set_index(["seed", "activation"]).success.unstack()
steps = CL[CL.cond.isin(PERT)].groupby(["seed", "activation"]).mean_steps.mean().unstack()
CT = pd.DataFrame(dict(nominal=nom.mean(), nominal_sd=nom.std(), robust=rob.mean(), robust_sd=rob.std(), degradation=(nom - rob).mean(), steps=steps.mean())).loc[["rule"] + ALL]; CT.to_csv(D / "rev_closed_loop_summary.csv"); out["CT"] = CT
W = []
for a in PER:
    for b in NON:
        for nm, M in (("robust", rob), ("nominal", nom)): W.append(dict(measure=nm, a=a, b=b, diff=(M[a] - M[b]).mean(), p=wil(M[a] - M[b])))
W = pd.DataFrame(W); W["p_holm"] = np.nan
for nm in W.measure.unique(): k = W.measure == nm; W.loc[k, "p_holm"] = holm(W.loc[k, "p"].tolist())
W.to_csv(D / "rev_closed_loop_tests.csv", index=False); out["CW"] = W
# does the explanation predict closed-loop robustness? (300 networks)
XG = {s: {r["activation"]: r for r in json.load(open(RS / f"xai_gennq_{s}.json")) if r["task"] == "cartpole_bc"} for s in SEEDS}
L = pd.DataFrame([dict(seed=s, activation=a, periodic=a in PER, robust=rob.loc[s, a], nominal=nom.loc[s, a], test=XG[s][a]["score"], truth_corr=XG[s][a]["truth_corr"],
                       permuted=XG[s][a]["permuted_rule_accuracy"], ig=XG[s][a]["ig_corr"], cf_agree=CP[s]["nets"][a]["cf_action_agree"], cond_truth=CP[s]["nets"][a]["cond_truth_corr"]) for s in SEEDS for a in ALL])
L.to_csv(D / "rev_xai_vs_control.csv", index=False)
CR = []
for m in ("test", "truth_corr", "permuted", "ig", "cf_agree", "cond_truth"):
    for g, Z in (("all", L), ("periodic", L[L.periodic]), ("non-periodic", L[~L.periodic])):
        r = stats.spearmanr(Z[m], Z.robust); CR.append(dict(metric=m, group=g, rho=r.statistic, p=r.pvalue, n=len(Z)))
CR = pd.DataFrame(CR); CR.to_csv(D / "rev_xai_vs_control_corr.csv", index=False); out["CR"] = CR

# ---------- explainability checks (adjustment 9)
X9 = []
for s in SEEDS:
    for a in ALL:
        n = CP[s]["nets"][a]; base = XG[s][a]["truth_corr"]
        r = dict(seed=s, activation=a, interventional=base, conditional=n["cond_truth_corr"], binary=n["binary_truth_corr"], closed_loop=n["closed_loop_truth_corr"],
                 cf_agree=n["cf_action_agree"], cf_spearman=n["cf_score_spearman"], test_spearman=n["test_score_spearman"], cond_irrelevant=sum(n["cond_share"][:2]), rule_cond_irrelevant=sum(n["cond_rule_share"][:2]))
        for B in (8, 16, 32, 64, 128):
            tc = [n["background"][f"{B}_{k}"]["truth_corr"] for k in range(3)]; sh = np.array([n["background"][f"{B}_{k}"]["share"] for k in range(3)])
            r[f"bg{B}"] = np.mean(tc); r[f"bg{B}_sd_share"] = float(sh.std(0).mean())
        X9.append(r)
X9 = pd.DataFrame(X9); X9.to_csv(D / "rev_xai_checks_raw.csv", index=False)
X9s = X9.drop(columns="seed").groupby("activation").mean().loc[ALL]; X9s.to_csv(D / "rev_xai_checks.csv"); out["X9"] = X9s
X9g = X9.assign(group=np.where(X9.activation.isin(PER), "periodic", "non-periodic")).drop(columns=["seed", "activation"]).groupby("group").agg(["mean", "min", "max"]); out["X9g"] = X9g
T9 = []
for m in ("conditional", "binary", "closed_loop", "cf_agree", "cf_spearman"):
    for a in PER:
        for b in NON:
            z = X9.pivot(index="seed", columns="activation", values=m); T9.append(dict(measure=m, a=a, b=b, diff=(z[a] - z[b]).mean(), p=wil(z[a] - z[b])))
T9 = pd.DataFrame(T9); T9["p_holm"] = np.nan
for m in T9.measure.unique(): k = T9.measure == m; T9.loc[k, "p_holm"] = holm(T9.loc[k, "p"].tolist())
T9.to_csv(D / "rev_xai_checks_tests.csv", index=False); out["T9"] = T9

# ---------- reparameterisation and optimisation dynamics (adjustment 1)
RP = pd.DataFrame([r for s in SEEDS for r in json.load(open(RV / f"reparam_{s}.json"))]); out["rep_check"] = RP.reproduces_ext.dropna().max()
def best_test(r, B=200):
    v = np.array(r["val"][:B]); i = int(np.argmax(v)); t = r["test"][i]; return -t if r["task"] == "mg" else t
def conv(r):
    """first epoch at which validation reaches 90% of the run's total improvement (from epoch 1 to its best)"""
    v = np.array(r["val"]); best = np.maximum.accumulate(v); g = best - v[0]; return int(np.argmax(g >= .9 * g[-1])) + 1 if g[-1] > 0 else 1
RP["test200"] = [best_test(r) for _, r in RP.iterrows()]; RP["test60"] = [best_test(r, 60) for _, r in RP.iterrows()]; RP["epochs90"] = [conv(r) for _, r in RP.iterrows()]
RP["grad_early"] = [np.mean(g[:10]) for g in RP.gradW1]; RP["grad_late"] = [np.mean(g[-20:]) for g in RP.gradW1]; RP["sat_late"] = [np.mean(g[-20:]) for g in RP.saturation]; RP["gain_late"] = [np.mean(g[-20:]) for g in RP.gain]
C1 = RP[RP.pair != "diag"].copy()
eqv = []
for (t, pr, s), g in C1.groupby(["task", "pair", "seed"]):
    a, b = g[g.arm == "genes"].iloc[0], g[g.arm == "equiv"].iloc[0]; eqv.append(np.abs(np.array(a["test"]) - np.array(b["test"])).max())
out["equiv_max_diff"] = max(eqv)
RS1 = C1.groupby(["task", "pair", "arm"]).agg(test200=("test200", "mean"), test60=("test60", "mean"), epochs90=("epochs90", "median"), grad_early=("grad_early", "mean"), sat_late=("sat_late", "mean"), beta=("beta", "mean")).reset_index()
RS1.to_csv(D / "rev_reparam.csv", index=False); out["RS1"] = RS1
RT = []
for (t, pr), g in C1.groupby(["task", "pair"]):
    z = g.pivot(index="seed", columns="arm", values="test200"); lg = (lambda x: np.log(x)) if t == "mg" else (lambda x: x)
    for a in ("genes", "init", "rate"): RT.append(dict(task=t, pair=pr, a=a, b="plain", diff=(lg(z[a]) - lg(z["plain"])).mean(), p=wil(lg(z[a]) - lg(z["plain"]))))
    RT.append(dict(task=t, pair=pr, a="init", b="genes", diff=(lg(z["init"]) - lg(z["genes"])).mean(), p=wil(lg(z["init"]) - lg(z["genes"]))))
    RT.append(dict(task=t, pair=pr, a="rate", b="genes", diff=(lg(z["rate"]) - lg(z["genes"])).mean(), p=wil(lg(z["rate"]) - lg(z["genes"]))))
RT = pd.DataFrame(RT); RT["p_holm"] = np.nan
for t in RT.task.unique(): k = RT.task == t; RT.loc[k, "p_holm"] = holm(RT.loc[k, "p"].tolist())
RT.to_csv(D / "rev_reparam_tests.csv", index=False); out["RT"] = RT
DG = RP[RP.pair == "diag"].groupby(["task", "act", "arm"]).agg(test200=("test200", "mean"), epochs90=("epochs90", "median"), grad_early=("grad_early", "mean"), grad_late=("grad_late", "mean"), sat_late=("sat_late", "mean"), gain=("gain_late", "mean"), beta=("beta", "median")).reset_index()
DG.to_csv(D / "rev_gradients.csv", index=False); out["DG"] = DG
# genes vs default within each family: change of gradient norm and of convergence (paired)
DT = []
for (t, a), g in RP[RP.pair == "diag"].groupby(["task", "act"]):
    z = {m: g.pivot(index="seed", columns="arm", values=m) for m in ("grad_early", "epochs90", "sat_late")}
    for m, Z in z.items(): DT.append(dict(task=t, act=a, measure=m, evolved=Z["evolved"].mean(), default=Z["default"].mean(), p=wil(Z["evolved"] - Z["default"])))
DT = pd.DataFrame(DT); DT["p_holm"] = np.nan
for t in DT.task.unique(): k = DT.task == t; DT.loc[k, "p_holm"] = holm(DT.loc[k, "p"].tolist())
DT.to_csv(D / "rev_gradients_tests.csv", index=False); out["DT"] = DT

# ---------- ablation (adjustment 4)
A5 = ["classical", "single", "entangled3", "tanh", "ptanh"]
AB = pd.DataFrame([r for a in A5 for s in SEEDS for r in json.load(open(RV / f"ablation_{a}_{s}.json"))]); out["abl_check"] = bool(AB[AB.matches_ext.notna()].matches_ext.all())
for a in A5:
    for s in SEEDS:
        e = ext[a, s] if (a, s) in ext else {(r["task"], r["arm"]): r for r in json.load(open(RS / f"ext_{a}_{s}.json"))}
        for t in ("iris", "mg", "cartpole_bc"):
            r = e[t, "default"]; AB.loc[len(AB)] = {**{k: np.nan for k in AB.columns}, "activation": a, "seed": s, "task": t, "mode": "fixed", "pick": "best", "sparsity": 0., "test200": r["test200"], "test60": r["test60"], "test20": r["test20"], "search_seconds": 0., "n_trained": 0}
AB.drop(columns=["front"]).to_csv(D / "rev_ablation_raw.csv", index=False)
MODES = ["fixed", "params", "mask", "joint", "random", "single"]
AS = AB[AB.pick == "best"].groupby(["task", "activation", "mode"]).agg(test200=("test200", "mean"), sd=("test200", "std"), sparsity=("sparsity", "mean"), search_s=("search_seconds", "mean"), n=("seed", "count")).reset_index(); AS.to_csv(D / "rev_ablation.csv", index=False); out["AS"] = AS
KN = AB[AB["mode"] == "joint"].pivot_table(index=["task", "activation", "seed"], columns="pick", values=["test200", "sparsity"]).groupby(["task", "activation"]).mean(); KN.to_csv(D / "rev_ablation_knee.csv"); out["KN"] = KN
AT = []
for (t, a), g in AB[AB.pick == "best"].groupby(["task", "activation"]):
    z = g.pivot(index="seed", columns="mode", values="test200"); lg = np.log if t == "mg" else (lambda x: x); sg = -1 if t == "mg" else 1
    for x, y in (("joint", "fixed"), ("params", "fixed"), ("mask", "fixed"), ("joint", "random"), ("joint", "single"), ("joint", "params"), ("joint", "mask")):
        if x in z and y in z: d = sg * (lg(z[x]) - lg(z[y])); AT.append(dict(task=t, activation=a, a=x, b=y, gain=d.mean(), p=wil(d)))
AT = pd.DataFrame(AT); AT["p_holm"] = np.nan
for t in AT.task.unique(): k = AT.task == t; AT.loc[k, "p_holm"] = holm(AT.loc[k, "p"].tolist())
AT.to_csv(D / "rev_ablation_tests.csv", index=False); out["AT"] = AT

# ---------- forecasting (adjustment 6)
FC = pd.DataFrame([r for a in A5 for s in SEEDS for r in json.load(open(RV / f"forecast_{a}_{s}.json"))]); BL = json.load(open(RV / "forecast_baselines.json"))
out["mg_check"] = max(abs(r.test200 - json_ext) for r, json_ext in ((r, {(q["task"], q["arm"]): q for q in json.load(open(RS / f"ext_{r.activation}_{r.seed}.json"))}["mg", "evolved"]["test200"]) for r in FC[FC.task == "mg"].itertuples()))
FT = FC.groupby(["task", "activation"]).agg(mse=("mse", "mean"), mse_sd=("mse", "std"), rmse=("rmse", "mean"), mae=("mae", "mean"), nrmse=("nrmse", "mean"), test60=("test60", "mean")).reset_index()
for t, b in BL.items():
    for nm, r in b.items(): FT.loc[len(FT)] = dict(task=t, activation=nm, mse=r["mse"], mse_sd=0, rmse=r["rmse"], mae=r["mae"], nrmse=r["nrmse"], test60=np.nan)
FT.to_csv(D / "rev_forecast.csv", index=False); out["FT"] = FT
MS = {(t, a): np.array([r for r in FC[(FC.task == t) & (FC.activation == a)].multistep]) for t in ("mg", "lorenz", "narma10") for a in A5}
sdv = {t: 1.0 for t in BL}
FM = pd.DataFrame([dict(task=t, activation=a, h=h + 1, rmse=MS[t, a][:, h].mean(), lo=np.percentile(MS[t, a][:, h], 25), hi=np.percentile(MS[t, a][:, h], 75)) for (t, a) in MS for h in range(20)] +
                  [dict(task=t, activation=nm, h=h + 1, rmse=r["multistep"][h], lo=np.nan, hi=np.nan) for t, b in BL.items() for nm, r in b.items() for h in range(20)])
FM.to_csv(D / "rev_forecast_multistep.csv", index=False); out["FM"] = FM
FTT = []
for t in ("mg", "lorenz", "narma10"):
    z = FC[FC.task == t].pivot(index="seed", columns="activation", values="mse")
    for a in ("classical", "single", "entangled3"):
        for b in ("tanh", "ptanh"): d = np.log(z[a] / z[b]); FTT.append(dict(task=t, a=a, b=b, ratio=float(np.exp(d.mean())), p=wil(d)))
    for a in A5:
        for h in (1, 5, 10, 20):
            v = MS[t, a][:, h - 1]; FTT.append(dict(task=t, a=a, b=f"linear_ar_h{h}", ratio=float(np.median(v) / BL[t]["linear_ar"]["multistep"][h - 1]), p=float(np.mean(v < BL[t]["linear_ar"]["multistep"][h - 1]))))
FTT = pd.DataFrame(FTT); k = ~FTT.b.str.startswith("linear"); FTT["p_holm"] = np.nan
for t in FTT.task.unique(): kk = k & (FTT.task == t); FTT.loc[kk, "p_holm"] = holm(FTT.loc[kk, "p"].tolist())
FTT.to_csv(D / "rev_forecast_tests.csv", index=False); out["FTT"] = FTT

# ---------- timing (adjustment 7)
TM = json.load(open(RV / "timing.json")); out["hw"] = TM["hardware"]
TC = pd.DataFrame([dict(width=r["width"], G=r["G"], closed_ms=1e3 * r["closed"]["median"], sv_ms=1e3 * r["statevector"]["median"], ratio=r["statevector"]["median"] / r["closed"]["median"], max_diff=r["max_abs_diff"]) for r in TM["closed_form"]])
TC.to_csv(D / "rev_timing_closed_form.csv", index=False); out["TC"] = TC
TN = pd.DataFrame([dict(task=r["task"], activation=r["activation"], epoch_ms=1e3 * r["epoch_seconds"]["median"], epoch_iqr=1e3 * (r["epoch_seconds"]["q3"] - r["epoch_seconds"]["q1"]), latency_us=1e6 * r["latency_seconds"]["median"],
                        throughput=r["throughput_per_s"], params=r["params_total"], params_active=r["params_active"]) for r in TM["networks"]])
srch = pd.DataFrame([dict(task=r["task"], activation=r["activation"], search_s=r["seconds"]) for f in glob.glob(str(RS / "gennq_*_*.json")) for r in json.load(open(f))]).groupby(["task", "activation"]).search_s.mean()
TN = TN.join(srch, on=["task", "activation"]); TN.to_csv(D / "rev_timing_networks.csv", index=False); out["TN"] = TN

# ---------- figures
def ci(v): v = np.asarray(v, float); b = np.random.default_rng(0).choice(v, (5000, len(v))).mean(1); return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def letter(ax, s): ax.text(-.16, 1.05, s, transform=ax.transAxes, fontweight="bold", fontsize=9)

# Shows: factorial_tost.png: (a) VQC accuracy for the 2x2 design; (b) 90% CIs of TOST differences against margins.
# Methods: 1. Accuracy over 30 seeds of the gradient-trained VQC-4 for both optimizers and encodings; bars = bootstrap 95% CI.
# 2. Paired differences over seeds; 90% t-intervals; shaded band = primary equivalence margin.
fig, ax = plt.subplots(1, 2, figsize=(7, 2.9), gridspec_kw=dict(width_ratios=(1, 1.5)))
for opt, c, mk in (("original", "#D55E00", "o"), ("corrected", "#0072B2", "s")):
    m = [ci(P[e, opt]) for e in ("original", "scaled")]
    ax[0].errorbar([0, 1], [x[0] for x in m], yerr=[[x[0] - x[1] for x in m], [x[2] - x[0] for x in m]], color=c, marker=mk, capsize=3, label=f"optimizer {opt}")
sv = np.mean([vq[s]["svm4"]["acc"] for s in SEEDS]); ax[0].axhline(sv, color="#555", ls=":", lw=1); ax[0].text(1.02, sv, "SVM", va="center", fontsize=7, color="#555")
ax[0].set_xticks([0, 1], ["original\nencoding", "scaled\nencoding"]); ax[0].set_xlim(-.3, 1.3); ax[0].set_ylabel("test accuracy"); ax[0].legend(fontsize=7, loc="upper left"); letter(ax[0], "a")
G2 = E[E.primary & ((E.family == "vqc") | (E.budget == 200))].reset_index(drop=True)
lab = [("VQC-4 vs SVM" if r.a == "grad_scaled" and r.b == "svm4" else "VQC-4 vs LR" if r.a == "grad_scaled" else "NSGA VQC-2 vs SVM") if r.family == "vqc" else f"{NAME[r.a]} vs {NAME[r.b]}" for r in G2.itertuples()]
for i, r in G2.iterrows():
    sc = 100 if r.family == "vqc" else 100; lo, hi, m, mg = sc * r.ci90_lo, sc * r.ci90_hi, sc * r["mean"], sc * r.margin
    ax[1].plot([lo, hi], [i, i], color="#0072B2" if r.equivalent else "#999", lw=2); ax[1].plot(m, i, "o", color="#0072B2" if r.equivalent else "#999", ms=3)
    ax[1].fill_betweenx([i - .4, i + .4], -mg, mg, color="#E8E8E8", zorder=0)
ax[1].axvline(0, color="#555", lw=.6); ax[1].set_yticks(range(len(G2)), lab, fontsize=7); ax[1].invert_yaxis()
ax[1].set_xlabel("difference: accuracy points (VQC rows) or log MSE ratio ×100 (Mackey–Glass, 200 epochs)"); letter(ax[1], "b")
fig.tight_layout(); fig.savefig(FIG / "rev_factorial_tost.png"); plt.close(fig)

# Shows: rev_reparam.png: Mackey-Glass validation MSE per epoch for tanh/GELU/sine with genes, fixed with init or rate scaled, or plain; plus early gradient norm.
# Methods: 1. Same evolved genes, mask and initial draws per seed; 2. median over 30 seeds; 3. 'equivalent' (scaled init and rate) overlaps 'genes' exactly.
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.5))
ARM = dict(genes=("#000000", "-", "genes ≡ equivalent fixed"), init=("#0072B2", "--", "init scaled"), rate=("#D55E00", "-.", "rate scaled"), plain=("#999999", ":", "plain fixed"))
for j, pr in enumerate(("ptanh", "pgelu", "sine")):
    g = C1[(C1.task == "mg") & (C1.pair == pr)]
    for arm, (c, ls, lb) in ARM.items():
        v = -np.median(np.array([x for x in g[g.arm == arm].val]), 0); ax[j].semilogy(np.arange(1, 201), np.minimum.accumulate(v), color=c, ls=ls, lw=1.2, label=lb)
    ax[j].set_title({"ptanh": "tanh", "pgelu": "GELU", "sine": "sine"}[pr], fontsize=8); ax[j].set_xlabel("epoch"); letter(ax[j], "abc"[j])
ax[0].set_ylabel("best validation MSE (median)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(.38, 1.07))
g = C1[(C1.task == "mg")]; arms = ["genes", "init", "rate", "plain"]
for k, pr in enumerate(("ptanh", "pgelu", "sine")):
    for i, arm in enumerate(arms):
        m, lo, hi = ci(g[(g.pair == pr) & (g.arm == arm)].grad_early); ax[3].errorbar(i + (k - 1) * .22, m, yerr=[[m - lo], [hi - m]], fmt="osD"[k], color=["#000", "#7F7F7F", "#CC79A7"][k], ms=3, capsize=2, label={"ptanh": "tanh", "pgelu": "GELU", "sine": "sine"}[pr] if i == 0 else None)
ax[3].set_xticks(range(4), arms, rotation=30); ax[3].set_ylabel("‖∇W₁‖, first 10 epochs"); ax[3].legend(fontsize=6); letter(ax[3], "d")
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(FIG / "rev_reparam.png", bbox_inches="tight"); plt.close(fig)

# Shows: rev_closed_loop.png: success rate (500 steps) vs perturbation for each activation and the rule; (e) robustness vs agreement with the rule.
fig, ax = plt.subplots(1, 5, figsize=(7.4, 2.6))
for j, (kind, xl) in enumerate((("noise", "observation noise (× SD)"), ("push", "push every 50 steps (N)"), ("pole_length", "pole length (× nominal)"), ("cart_mass", "cart mass (× nominal)"))):
    for a in ["rule"] + ALL:
        z = CS[CS.cond.str.startswith(kind) | ((CS.cond == "nominal_1") & (kind in ("pole_length", "cart_mass", "noise", "push")))].copy()
        z = z[z.activation == a]; z["level"] = [0. if c == "nominal_1" and kind in ("noise", "push") else 1. if c == "nominal_1" else float(c.rsplit("_", 1)[1]) for c in z.cond]; z = z.sort_values("level")
        ax[j].plot(z.level, z.success, color="#000" if a == "rule" else COL[a], lw=2 if a == "rule" else 1, ls="--" if a == "rule" else "-", marker="o" if a in PER else None, ms=2, label=("Rule" if a == "rule" else NAME[a]) if j == 0 else None)
    ax[j].set_xlabel(xl, fontsize=7); ax[j].set_ylim(-.03, 1.03); letter(ax[j], "abcd"[j])
ax[0].set_ylabel("success rate"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=6, fontsize=6.5, bbox_to_anchor=(.5, 1.12))
ax[4].scatter(L[~L.periodic].truth_corr, L[~L.periodic].robust, s=5, color="#777", label="non-periodic"); ax[4].scatter(L[L.periodic].truth_corr, L[L.periodic].robust, s=5, color="#0072B2", label="periodic")
ax[4].set_xlabel("attribution agreement with rule", fontsize=7); ax[4].set_ylabel("mean success, perturbed"); ax[4].legend(fontsize=6); letter(ax[4], "e")
fig.tight_layout(); fig.savefig(FIG / "rev_closed_loop.png", bbox_inches="tight"); plt.close(fig)

# Shows: rev_ablation.png: gain of each search variant relative to no search (MG: log MSE ratio, sign so that positive is better; CartPole/Iris: accuracy) and pooled Pareto fronts.
fig, ax = plt.subplots(1, 4, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=(1, 1, 1, 1.15)))
for j, t in enumerate(("iris", "mg", "cartpole_bc")):
    g = AB[AB.pick == "best"]
    for k, a in enumerate(A5):
        z = g[(g.task == t) & (g.activation == a)].pivot(index="seed", columns="mode", values="test200")
        for i, md in enumerate(MODES[1:]):
            if md not in z: continue
            d = (-(np.log(z[md]) - np.log(z["fixed"])) * 100) if t == "mg" else (z[md] - z["fixed"]) * 100; m, lo, hi = ci(d)
            ax[j].errorbar(i + (k - 2) * .13, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=2.5, color=COL[a], capsize=1.5, lw=.8, label=NAME[a] if (j == 0 and i == 0) else None)
    ax[j].axhline(0, color="#555", lw=.6); ax[j].set_xticks(range(5), MODES[1:], rotation=35, fontsize=7); ax[j].set_title({"iris": "Iris", "mg": "Mackey–Glass", "cartpole_bc": "CartPole-BC"}[t], fontsize=8); letter(ax[j], "abc"[j])
ax[0].set_ylabel("gain over no search", fontsize=7); ax[1].set_ylabel("−Δ ln MSE ×100", fontsize=7); ax[2].set_ylabel("accuracy points", fontsize=7); ax[0].set_ylabel("accuracy points", fontsize=7); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=6.5, frameon=False, bbox_to_anchor=(.5, 1.03))
fr = AB[(AB["mode"] == "joint") & (AB.pick == "best") & (AB.task == "mg") & (AB.activation == "classical")]
for f in fr.front: f = np.array(f); ax[3].plot(f[:, 1], f[:, 0] * 1e3, ".", color="#56B4E9", ms=2)
kk = AB[(AB["mode"] == "joint") & (AB.task == "mg") & (AB.activation == "classical")]
ax[3].plot(kk[kk.pick == "best"].sparsity, kk[kk.pick == "best"].val200 * 1e3 if "val200" in kk else kk[kk.pick == "best"].test200 * 1e3, "o", mfc="none", color="#000", ms=4, label="best validation")
ax[3].plot(kk[kk.pick == "knee"].sparsity, kk[kk.pick == "knee"].test200 * 1e3, "^", mfc="none", color="#D55E00", ms=4, label="knee (after 200 epochs)")
ax[3].set_xlabel("sparsity"); ax[3].set_ylabel("MSE ×10³"); ax[3].set_yscale("log"); ax[3].set_title("Fronts, quantum-inspired", fontsize=8); ax[3].legend(fontsize=6, loc="upper left", frameon=False); ax[3].set_ylim(top=ax[3].get_ylim()[1] * 6); letter(ax[3], "d")
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(FIG / "rev_ablation.png", bbox_inches="tight"); plt.close(fig)

# Shows: rev_forecast.png: RMSE of iterated forecasts vs horizon for three systems, five activations and two baselines.
fig, ax = plt.subplots(1, 3, figsize=(7, 2.5))
for j, t in enumerate(("mg", "lorenz", "narma10")):
    for a in A5 + ["persistence", "linear_ar"]:
        z = FM[(FM.task == t) & (FM.activation == a)]
        ax[j].plot(z.h, z.rmse, color={"persistence": "#000", "linear_ar": "#E69F00"}.get(a, COL.get(a)), ls="--" if a in ("persistence", "linear_ar") else "-", lw=1.1, label={"persistence": "Persistence", "linear_ar": "Linear AR"}.get(a, NAME.get(a)))
    ax[j].set_title({"mg": "Mackey–Glass", "lorenz": "Lorenz ($x$)", "narma10": "NARMA10"}[t], fontsize=8); ax[j].set_xlabel("horizon (steps)"); ax[j].set_yscale("log"); letter(ax[j], "abc"[j])
ax[0].set_ylabel("RMSE (scaled units)"); fig.legend(*ax[2].get_legend_handles_labels(), loc="upper center", ncol=7, fontsize=6.5, frameon=False, bbox_to_anchor=(.5, 1.06))
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(FIG / "rev_forecast.png", bbox_inches="tight"); plt.close(fig)

if V:
    for k, v in out.items():
        print(f"===== {k}"); print(v.round(4).to_string() if isinstance(v, pd.DataFrame) else v)
    print(E[E.primary].round(4).to_string())
