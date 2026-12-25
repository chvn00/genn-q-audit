"""Tables, statistics and figures of the explainability analysis (data/seed_results/xai_*.json)."""
import json, os, sys
from itertools import product
import numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_extended as X
from analysis import ROOT, R, FIG, NAME, COL, MK, TASK, holm, boot, wil, stats
ALL = X.ALL; PER = ["classical", "single", "entangled2", "entangled3", "sine"]; NON = ["relu", "tanh", "gelu", "ptanh", "pgelu"]; V = "-v" in sys.argv
g = pd.DataFrame([r for f in sorted(R.glob("xai_gennq_*.json")) for r in json.load(open(f))]); q = [json.load(open(f)) for f in sorted(R.glob("xai_vqc_*.json"))]
print("xai seeds", g.seed.nunique(), len(g), "| vqc", len(q), "| completeness", g.completeness_error.max(), max(m["completeness_error"] for s in q for m in s["models"].values()))
rng = np.random.default_rng(3)
def shares(t, a): return np.array(g[(g.task == t) & (g.activation == a)].sort_values("seed").importance.tolist())
def stab(M): c = np.corrcoef(np.apply_along_axis(stats.rankdata, 1, M)); return c[np.triu_indices(len(M), 1)].mean()
# quality of the explanations
rows = []
for t in TASK:
    for a in ALL:
        s = g[(g.task == t) & (g.activation == a)]; k = 1 if t != "mg" else 3; F = {n: np.array([x[n] for x in s.fidelity]) for n in ("top", "random", "bottom")}; b = F["top"][:, 0]; sg = -1 if t != "mg" else 1
        dmg = {n: sg * (v[:, k] - b) for n, v in F.items()}; rows.append(dict(task=t, activation=a, k=k, **{f"damage_{n}": v.mean() for n, v in dmg.items()}, ratio=dmg["top"].mean() / dmg["random"].mean(), top_gt_random=(dmg["top"] > dmg["random"]).mean(), top_gt_bottom=(dmg["top"] > dmg["bottom"]).mean(), ig=s.ig_corr.median(), sanity=s.sanity.median(), stability=stab(shares(t, a))))
Ql = pd.DataFrame(rows); Ql.to_csv(ROOT / "data" / "xai_quality.csv", index=False)
# agreement with the known rule
c = g[g.task == "cartpole_bc"].copy(); c["irrelevant"] = [x[0] + x[1] for x in c.importance]; c["theta"] = [x[2] for x in c.importance]; c["thetadot"] = [x[3] for x in c.importance]; true = np.array(c[c.activation == "relu"].true_importance.tolist())
T = {m: c.pivot(index="seed", columns="activation", values=m)[ALL] for m in ("truth_corr", "permuted_rule_accuracy", "irrelevant", "theta", "thetadot", "score", "monotone_units", "phase_range")}
K = pd.DataFrame({m: v.mean() for m, v in T.items()}).join(pd.DataFrame({m + "_sd": v.std() for m, v in T.items()})); K.to_csv(ROOT / "data" / "xai_cartpole.csv")
W = []
for m in ("truth_corr", "permuted_rule_accuracy", "irrelevant"):
    pr = list(product(PER, NON)); ps = [wil(T[m][a] - T[m][b]) for a, b in pr]; W += [dict(measure=m, a=a, b=b, diff=(T[m][a] - T[m][b]).mean(), p=p, p_holm=h) for (a, b), p, h in zip(pr, ps, holm(ps))]
W = pd.DataFrame(W); W.to_csv(ROOT / "data" / "xai_cartpole_tests.csv", index=False)
# units
U = []
for _, r in g.iterrows():
    d = np.array(r.unit_increase); p = np.clip(d, 0, None); top = np.sort(p)[::-1]; U.append(dict(task=r.task, activation=r.activation, seed=r.seed, active=len(d), harmless=(d <= (0 if r.task != "mg" else .01 * r.score_units)).mean(), top1=top[0] / max(top.sum(), 1e-12), eff=top.sum() ** 2 / max((top ** 2).sum(), 1e-12), monotone=r.monotone_units, phase=r.phase_range))
U = pd.DataFrame(U); U.to_csv(ROOT / "data" / "xai_units.csv", index=False); Um = U.groupby(["task", "activation"])[["active", "harmless", "top1", "eff", "monotone", "phase"]].mean()
B = []
for G_, a in ((2, "entangled2"), (3, "entangled3"), (3, "single")):
    for _, r in g[g.activation == a].iterrows():
        d = np.array(r.unit_increase); u = np.array(r.unit); m = np.mean(d)
        if m > 0: B += [dict(task=r.task, activation=a, seed=r.seed, pos=p + 1, rel=d[u % G_ == p].mean() / m) for p in range(G_) if (u % G_ == p).any()]
B = pd.DataFrame(B); Bm = B.groupby(["task", "activation", "pos"]).rel.agg(["mean", "median", "count"]); Bm.to_csv(ROOT / "data" / "xai_block_position.csv")
# share of the sinusoidal term in the quantum-inspired activation against agreement with the rule (exploratory)
ex = {s: next(r for r in json.load(open(R / f"ext_classical_{s}.json")) if r["task"] == "cartpole_bc" and r["arm"] == "evolved") for s in T["truth_corr"].index}
LK = pd.DataFrame([dict(seed=s, sin2phi=float(np.mean(np.sin(np.atleast_1d(np.array(r["phi"]))) ** 2)), beta=float(np.mean(r["beta"])), truth_corr=T["truth_corr"]["classical"][s], permuted=T["permuted_rule_accuracy"]["classical"][s]) for s, r in ex.items()]); LK.to_csv(ROOT / "data" / "xai_classical_mixture.csv", index=False)
BT = []
for t, a, l in (("mg", "entangled2", 2), ("mg", "entangled3", 3), ("cartpole_bc", "entangled2", 2), ("cartpole_bc", "entangled3", 3), ("mg", "single", 3), ("cartpole_bc", "single", 3)):
    z = B[(B.task == t) & (B.activation == a)].pivot(index="seed", columns="pos", values="rel"); BT.append(dict(task=t, activation=a, last=l, median_diff=(z[1] - z[l]).median(), p=wil((z[1] - z[l]).values)))
BT = pd.DataFrame(BT); BT["p_holm"] = holm(BT.p.tolist()); BT.to_csv(ROOT / "data" / "xai_block_tests.csv", index=False)
# vqc
VM = ["vqc_original", "vqc_scaled", "lr", "svm"]; VN = dict(vqc_original="VQC, original", vqc_scaled="VQC, scaled", lr="Logistic regr.", svm="SVM"); VC = dict(vqc_original="#D55E00", vqc_scaled="#0072B2", lr="#333333", svm="#009E73")
FAM = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity", "concave pts", "symmetry", "fractal dim."]; grid = np.array(q[0]["grid"])
P = {m: np.array([(lambda z: z / z.sum())(np.abs(s["models"][m]["pc"]).mean(0)) for s in q]) for m in VM}; Fm = {m: np.array([(lambda z: z / z.sum())(np.abs(s["models"][m]["families"]).mean(0)) for s in q]) for m in VM}
vr = []
for m in VM:
    ag = [np.corrcoef(np.ravel(s["models"][m]["pc"]), np.ravel(s["models"]["lr"]["pc"]))[0, 1] for s in q]; fa = [np.corrcoef(np.ravel(s["models"][m]["families"]), np.ravel(s["models"]["lr"]["families"]))[0, 1] for s in q]; mo = []
    for s in q: z = np.diff(s["models"][m]["pdp"]); mo.append(abs(z.sum()) / np.abs(z).sum())
    vr.append(dict(model=m, acc=np.mean([s["models"][m]["acc"] for s in q]), pc1=P[m][:, 0].mean(), pc1_sd=P[m][:, 0].std(ddof=1), agree_pc=np.mean(ag), agree_pc_sd=np.std(ag, ddof=1), agree_fam=np.mean(fa), agree_fam_sd=np.std(fa, ddof=1), monotonicity=np.mean(mo), monotonicity_sd=np.std(mo, ddof=1), stability=stab(Fm[m])))
VR = pd.DataFrame(vr); VR.to_csv(ROOT / "data" / "xai_vqc.csv", index=False)

# ---- figures
fig, ax = plt.subplots(1, 3, figsize=(7, 3.9), gridspec_kw=dict(width_ratios=(1.1, 1, 1))); w = ["rule"] + ALL; cc = ["#CC79A7", "#E69F00", "#56B4E9", "#0072B2"]; bot = np.zeros(11)
M = np.vstack([true.mean(0)] + [shares("cartpole_bc", a).mean(0) for a in ALL])
for i, n in enumerate(("position", "velocity", "angle", "angular vel.")): ax[0].barh(range(11), M[:, i], left=bot, color=cc[i], label=n, height=.75, edgecolor="white", lw=.5); bot += M[:, i]
ax[0].set_yticks(range(11), ["True rule"] + [NAME[a] for a in ALL], fontsize=8); ax[0].invert_yaxis(); ax[0].set_xlabel("share of attribution"); ax[0].set_title("(a) Importance"); ax[0].legend(loc="upper center", bbox_to_anchor=(.4, 1.38), ncol=2, fontsize=8, handlelength=1, columnspacing=.8)
for A, m, l in ((ax[1], "truth_corr", "(b) Agreement with rule"), (ax[2], "permuted_rule_accuracy", "(c) Permuted states")):
    for n, a in enumerate(ALL): v = T[m][a].dropna(); A.scatter(v, n + rng.uniform(-.18, .18, len(v)), s=6, alpha=.4, color=COL[a], marker=MK[a], lw=0); A.plot([v.median()] * 2, [n - .33, n + .33], color=COL[a], lw=2)
    A.set_yticks(range(10), [NAME[a] for a in ALL], fontsize=8); A.invert_yaxis(); A.set_title(l)
ax[1].set_xlabel("correlation with attributions\nof the true rule"); ax[2].set_xlabel("accuracy against the rule"); fig.tight_layout(w_pad=.6); fig.savefig(FIG / "xai_cartpole.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7, 3.1), gridspec_kw=dict(width_ratios=(1, 2.5)))
for A, t, lab in ((ax[0], "iris", ["sepal\nlength", "sepal\nwidth", "petal\nlength", "petal\nwidth"]), (ax[1], "mg", [f"$t-{11-i}$" if i < 11 else "$t$" for i in range(12)])):
    M = np.array([shares(t, a).mean(0) for a in ALL]); im = A.imshow(M, cmap="Blues", vmin=0, vmax=M.max(), aspect="auto"); A.set_yticks(range(10), [NAME[a] for a in ALL] if t == "iris" else [""] * 10, fontsize=7); A.set_xticks(range(len(lab)), lab, fontsize=7)
    for i in range(10):
        for j in range(M.shape[1]): A.text(j, i, f"{M[i,j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7, color="white" if M[i, j] > .6 * M.max() else "black")
    A.set_title(("(a) " if t == "iris" else "(b) ") + TASK[t]); A.spines[:].set_visible(False); A.tick_params(length=0)
fig.tight_layout(); fig.savefig(FIG / "xai_importance.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7, 2.5))
for A, t in zip(ax, TASK):
    for grp, col, ls in ((PER, "#0072B2", "-"), (NON, "#D55E00", "--")):
        for n, mk in (("top", "o"), ("random", "s"), ("bottom", "^")):
            y = np.mean([x[n] for x in g[(g.task == t) & g.activation.isin(grp)].fidelity], 0); A.plot(range(len(y)), y, ls, color=col, marker=mk, ms=3, lw=1.1, label=f"{'periodic' if grp is PER else 'non-periodic'}, {n if n == 'random' else ('most' if n == 'top' else 'least') + ' relevant first'}")
    A.set_title(TASK[t]); A.set_xlabel("inputs replaced"); A.set_ylabel("test MSE" if t == "mg" else "accuracy"); A.set_xticks(range(0, 13, 3) if t == "mg" else range(5))
fig.tight_layout(); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.14), fontsize=7); fig.savefig(FIG / "xai_fidelity.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7, 2.7), gridspec_kw=dict(width_ratios=(1.5, 1, 1)))
for j, t in enumerate(TASK):
    for n, a in enumerate(ALL): v = U[(U.task == t) & (U.activation == a)].harmless.mean(); ax[0].scatter(n + (j - 1) * .22, v, s=20, marker="o^s"[j], color=("#0072B2", "#D55E00", "#009E73")[j], label=TASK[t] if n == 0 else None)
    for n, a in enumerate(("single", "entangled2", "entangled3", "sine")): v = U[(U.task == t) & (U.activation == a)].monotone; ax[1].bar(n + (j - 1) * .27, v.mean(), .25, color=("#0072B2", "#D55E00", "#009E73")[j], hatch=("", "//", "..")[j], edgecolor="white", lw=.4)
ax[0].set_xticks(range(10), [NAME[a] for a in ALL], rotation=60, ha="right", fontsize=7); ax[0].set_ylabel("fraction of active units"); ax[0].set_title("(a) Units removable without loss"); ax[0].set_ylim(0, None)
ax[1].set_xticks(range(4), [NAME[a] for a in ("single", "entangled2", "entangled3", "sine")], rotation=60, ha="right", fontsize=7); ax[1].set_ylabel("fraction of active units"); ax[1].set_title("(b) Monotone operation"); ax[1].set_ylim(0, 1)
for j, t in enumerate(TASK):
    for a, ls in (("entangled2", "-"), ("entangled3", "--")) if t != "iris" else (): m = Bm.loc[t, a]["median"]; ax[2].plot(m.index, m, ls, color=("#0072B2", "#D55E00", "#009E73")[j], marker="o^s"[j], ms=4, lw=1.1)
ax[2].axhline(1, color="#333", lw=.7, ls=":"); ax[2].set_xticks([1, 2, 3]); ax[2].set_xlabel("position in block"); ax[2].set_ylabel("relative importance"); ax[2].set_title("(c) Entangled blocks")
fig.tight_layout(w_pad=.8); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.07), fontsize=7); fig.savefig(FIG / "xai_units.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7, 2.9), gridspec_kw=dict(width_ratios=(1, 1.15, 1.35)))
for n, m in enumerate(VM):
    ax[0].bar(np.arange(4) + (n - 1.5) * .2, P[m].mean(0), .19, color=VC[m], label=VN[m], hatch=("//", "", "..", "xx")[n], edgecolor="white", lw=.4); y = np.array([s["models"][m]["pdp"] for s in q]); y = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True); y = np.median(y, 0); ax[1].plot(grid, y, color=VC[m], lw=1.3, ls=("-", "-", "--", ":")[n])
ax[0].set_xticks(range(4), ["PC1", "PC2", "PC3", "PC4"]); ax[0].set_ylabel("share of attribution"); ax[0].set_title("(a) Components"); ax[1].set_xlabel("first component"); ax[1].set_ylabel("partial dependence (standardized)"); ax[1].set_title("(b) Response to PC1")
M = np.array([Fm[m].mean(0) for m in VM]); ax[2].imshow(M.T, cmap="Blues", vmin=0, aspect="auto"); ax[2].set_yticks(range(10), FAM, fontsize=7); ax[2].set_xticks(range(4), ["VQC\norig.", "VQC\nscaled", "LR", "SVM"], fontsize=7); ax[2].spines[:].set_visible(False); ax[2].tick_params(length=0); ax[2].set_title("(c) Measurement families")
for i in range(4):
    for j in range(10): ax[2].text(i, j, f"{M[i,j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7, color="white" if M[i, j] > .6 * M.max() else "black")
fig.tight_layout(); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.07), fontsize=7); fig.savefig(FIG / "xai_vqc.png"); plt.close(fig)
if V:
    pd.set_option("display.width", 230, "display.max_rows", 300, "display.max_columns", 40)
    print("\n=====XAI"); print(LK.drop(columns="seed").corr("spearman").round(3).to_string()); print(stats.spearmanr(LK.sin2phi, LK.truth_corr), stats.spearmanr(LK.sin2phi, LK.permuted)); print(BT.round(5).to_string()); print("true shares", true.mean(0).round(3)); print(K.round(3).to_string()); print(W.round(5).to_string()); print(Ql.round(3).to_string()); print(Um.round(3).to_string()); print(Bm.round(3).to_string()); print(VR.round(3).to_string())
    print(pd.DataFrame({m: Fm[m].mean(0) for m in VM}, index=FAM).round(3).to_string()); print(pd.DataFrame({m: P[m].mean(0) for m in VM}).round(3).to_string())
    for t in ("iris", "mg"): print(t, pd.DataFrame({a: shares(t, a).mean(0) for a in ALL}).round(3).T.to_string())
