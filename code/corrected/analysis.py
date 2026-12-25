"""Builds every table (data/*.csv, manuscript table bodies), statistic and figure from data/seed_results."""
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "data" / "seed_results"; FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlesize": 9, "axes.titlelocation": "left", "legend.frameon": False})
ACTS = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu"]
NAME = dict(classical="Q-inspired", single="Single-qubit", entangled2="Ent. $G$=2", entangled3="Ent. $G$=3", relu="ReLU", tanh="tanh", gelu="GELU")
COL = dict(zip(ACTS, ["#0072B2", "#D55E00", "#009E73", "#56B4E9", "#6B6B6B", "#6B6B6B", "#6B6B6B"])); MK = dict(zip(ACTS, "osD^vPX"))
TASK = dict(iris="Iris", mg="Mackey-Glass", cartpole_bc="CartPole-BC")


def holm(p):
    p = np.asarray(p); o = np.argsort(p); q = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))); out = np.empty(len(p)); out[o] = np.minimum(q, 1); return out


def boot(d, n=10000):
    i = np.random.default_rng(0).integers(0, len(d), (n, len(d))); return np.percentile(np.asarray(d)[i].mean(1), [2.5, 97.5])


def wil(d):
    d = np.round(np.asarray(d), 12); return 1.0 if not d.any() else stats.wilcoxon(d).pvalue


raw = [r for f in sorted(R.glob("gennq_*.json")) for r in json.load(open(f))]
G = pd.DataFrame([{k: v for k, v in r.items() if "curve" not in k} for r in raw]); G.to_csv(ROOT / "data" / "gennq_corrected_all_runs.csv", index=False)
V = pd.DataFrame([dict(seed=d["seed"], model=m, **{k: v for k, v in x.items() if k != "front"}) for f in sorted(R.glob("vqc_*.json")) for d in [json.load(open(f))] for m, x in d["results"].items()])
V.to_csv(ROOT / "data" / "vqc_corrected_all_runs.csv", index=False)
print("GENN-Q runs", len(G), "seeds", G.seed.nunique(), "| VQC seeds", V.seed.nunique())
summ, pairs = [], []
for t in TASK:
    for B in (20, 60):
        P = G[G.task == t].pivot(index="seed", columns="activation", values=f"test{B}")[ACTS].dropna(); Q = G[G.task == t].pivot(index="seed", columns="activation", values=f"val{B}")[ACTS].loc[P.index]
        fr = stats.friedmanchisquare(*[P[a].round(9) for a in ACTS]); pr = list(combinations(ACTS, 2)); ps = [wil(P[a] - P[b]) for a, b in pr]
        for a in ACTS:
            q1, md, q3 = P[a].quantile([.25, .5, .75]); summ.append(dict(task=t, epochs=B, activation=a, n=len(P), mean=P[a].mean(), sd=P[a].std(), median=md, q1=q1, q3=q3, val_mean=Q[a].mean(), friedman_chi2=fr.statistic, friedman_p=fr.pvalue, mean_rank=(P.rank(axis=1, ascending=(t == "mg")))[a].mean()))
        for (a, b), p, h in zip(pr, ps, holm(ps)):
            lo, hi = boot(P[a] - P[b]); pairs.append(dict(task=t, epochs=B, a=a, b=b, diff=(P[a] - P[b]).mean(), lo=lo, hi=hi, p=p, p_holm=h))
S, PW = pd.DataFrame(summ), pd.DataFrame(pairs); S.to_csv(ROOT / "data" / "gennq_summary.csv", index=False); PW.to_csv(ROOT / "data" / "gennq_pairwise.csv", index=False)
W = V.pivot(index="seed", columns="model", values="acc"); ms = [m for m in W if m not in ("svm4",)]; ps = [wil(W[m] - W.svm4) for m in ms]
VS = pd.DataFrame([dict(model=m, acc=W[m].mean(), sd=W[m].std(), min=W[m].min(), max=W[m].max(), f1=V[V.model == m].f1.mean(), diff_svm4=(W[m] - W.svm4).mean(), lo=boot(W[m] - W.svm4)[0], hi=boot(W[m] - W.svm4)[1], p=p, p_holm=h) for m, p, h in zip(ms + ["svm4"], ps + [np.nan], list(holm(ps)) + [np.nan])]); VS.to_csv(ROOT / "data" / "vqc_summary.csv", index=False)

# ---- table bodies for the manuscript
def cell(r, t, best):
    s = f"{1e3*r['mean']:.2f}\\pm{1e3*r.sd:.2f}" if t == "mg" else f"{r['mean']:.3f}\\pm{r.sd:.3f}"; return f"$\\mathbf{{{s}}}$" if best else f"${s}$"
for B in (20, 60):
    L = []
    for a in ACTS:
        row = [NAME[a]]
        for t in TASK:
            X = S[(S.task == t) & (S.epochs == B)].set_index("activation"); b = X["mean"].idxmin() if t == "mg" else X["mean"].idxmax(); row.append(cell(X.loc[a], t, a == b))
        L.append(" & ".join(row) + r" \\")
    f = []
    for t in TASK:
        x = S[(S.task == t) & (S.epochs == B)].iloc[0]; e = f"{x.friedman_p:.3f}" if x.friedman_p >= .001 else "{:.1f}\\times10^{{{}}}".format(*(lambda m, k: (float(m), int(k)))(*f"{x.friedman_p:.1e}".split("e"))); f.append(f"${x.friedman_chi2:.1f}$ (${e}$)")
    (ROOT / "data" / f"table_gennq_{B}.tex").write_text("\n".join(L) + "\n\\midrule\nFriedman $\\chi^2_6$ ($p$) & " + " & ".join(f) + r" \\" + "\n")

# ---- figures
x = np.linspace(-4, 4, 400); fig, ax = plt.subplots(1, 3, figsize=(7, 2.1), sharey=True)
for p, c, ls in ((0.2, "#0072B2", "-"), (.7, "#D55E00", "--"), (1.3, "#009E73", ":")):
    th = 2 * p + 1.5 * x
    for A, y in zip(ax, (np.cos(p) ** 2 * np.tanh(x) + np.sin(p) ** 2 * np.sin(1.5 * x), np.cos(th), np.cos(th) ** 2)): A.plot(x, y, ls, color=c, lw=1.4, label=rf"$\phi$={p}")
for A, l, t in zip(ax, "abc", ("Quantum-inspired", "Single-qubit", "Entangled, second unit")): A.set_title(f"({l}) {t}"); A.set_xlabel("pre-activation $x$"); A.set_ylim(-1.15, 1.15)
ax[0].set_ylabel("activation"); fig.tight_layout(); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.1), handlelength=2.2); fig.savefig(FIG / "activations.png"); plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(7, 3.0))
def box(A, x, w, s, c): A.add_patch(FancyBboxPatch((x, .12), w, .5, boxstyle="round,pad=0.01", fc=c, ec="#333", lw=.8)); A.text(x + w / 2, .37, s, ha="center", va="center", fontsize=7.5)
def arr(A, a, b): A.annotate("", (b, .37), (a, .37), arrowprops=dict(arrowstyle="->", lw=1))
for A, t, b1, b2, c1, c2 in ((ax[0], "(a) Original protocol", "Evaluation split (20%)", "Reported number:\nsame evaluation split", "#F6C9A8", "#F6C9A8"), (ax[1], "(b) Corrected protocol", "Validation split (20%)", "Reported number:\ntest split (20%), read once", "#CFE3F3", "#CDE8D5")):
    A.set_xlim(0, 1); A.set_ylim(0, 1); A.axis("off"); A.set_title(t)
    box(A, .01, .17, "Training split\n" + ("(80%)" if "a)" in t else "(60%)"), "#EEE"); box(A, .23, .22, "NSGA-II, 5 generations\n10-epoch fitness", "white"); box(A, .50, .20, "Final training\nbest checkpoint", "white"); box(A, .75, .24, b2, c2)
    for a, b in ((.195, .22), (.465, .49), (.715, .74)): arr(A, a, b)
    A.text(.465, .92, b1 + " selects candidates and checkpoint", ha="center", va="center", fontsize=7.5, bbox=dict(fc=c1, ec="#333", lw=.8, boxstyle="round,pad=0.25"))
    for xx in (.34, .60): A.annotate("", (xx, .64), (xx, .83), arrowprops=dict(arrowstyle="->", lw=1))
fig.tight_layout(h_pad=.4); fig.savefig(FIG / "protocol.png"); plt.close(fig)

rng = np.random.default_rng(1); fig, ax = plt.subplots(figsize=(7, 2.9))
gp = [("grad", "Gradient"), ("grad_lr", "Gradient\n+ readout"), ("ga", "GA"), ("ga_lr", "GA\n+ readout"), ("untrained_lr", "Untrained\n+ readout"), ("nsga", "NSGA-II\n(VQC-2)")]
for i, (k, _) in enumerate(gp):
    for s, (arm, c, m) in enumerate((("original", "#D55E00", "o"), ("scaled", "#0072B2", "^"))):
        v = W[f"{k}_{arm}"]; xx = i + (s - .5) * .4; ax.scatter(xx + rng.uniform(-.08, .08, len(v)), v, s=7, color=c, alpha=.45, marker=m, lw=0); ax.plot([xx - .15, xx + .15], [v.median()] * 2, color=c, lw=2, label=("original encoding" if s == 0 else "scaled encoding") if i == 0 else None)
ax.axhline(W.majority.mean(), color="#333", lw=.9, ls=":"); ax.text(-.47, W.majority.mean() + .04, "majority\nclass", ha="left", va="bottom", fontsize=7)
ax.axhline(W.svm4.mean(), color="#333", lw=.9, ls="--"); ax.text(5.48, W.svm4.mean() + .022, "SVM (mean)", ha="right", fontsize=7)
ax.set_xticks(range(6), [n for _, n in gp]); ax.set_ylabel("test accuracy"); ax.set_ylim(.4, 1.02); ax.set_xlim(-.5, 5.5); ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.14)); fig.savefig(FIG / "vqc_corrected.png"); plt.close(fig)

fig, ax = plt.subplots(2, 3, figsize=(7, 4.3), sharex=True)
for j, t in enumerate(TASK):
    for i, B in enumerate((20, 60)):
        A = ax[i, j]; P = G[G.task == t].pivot(index="seed", columns="activation", values=f"test{B}")[ACTS]; k = 1e3 if t == "mg" else 1
        for a, n in zip(ACTS, range(7)): A.scatter(n + rng.uniform(-.17, .17, len(P)), P[a] * k, s=7, alpha=.45, color=COL[a], marker=MK[a], lw=0); A.plot([n - .3, n + .3], [P[a].median() * k] * 2, color=COL[a], lw=2)
        A.set_title((f"{TASK[t]}, " if 1 else "") + f"{B} epochs"); A.set_xticks(range(7), [NAME[a] for a in ACTS], rotation=55, ha="right"); A.margins(y=.08)
        A.set_ylabel({"mg": "test MSE ($\\times10^{-3}$)"}.get(t, "test accuracy"))
fig.tight_layout(w_pad=1.8); fig.savefig(FIG / "gennq_corrected.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7, 2.5))
for A, t in zip(ax, TASK):
    for a in ACTS:
        c = np.median([r["test_curve"] for r in raw if r["task"] == t and r["activation"] == a], 0) * (-1e3 if t == "mg" else 1)
        A.plot(range(1, 61), c, color=COL[a], lw=1.2, marker=MK[a], markevery=(5, 15), ms=3.2, ls="-" if a in ACTS[:4] else (0, (4, 2)), label=NAME[a])
    A.axvline(20, color="#333", lw=.8, ls=":"); A.set_title(TASK[t]); A.set_xlabel("epoch"); A.set_ylabel("test MSE ($\\times10^{-3}$)" if t == "mg" else "test accuracy")
ax[1].set_yscale("log"); ax[1].set_yticks([.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]); ax[1].minorticks_off()
fig.tight_layout(); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=7, bbox_to_anchor=(.5, 1.07), columnspacing=1, handlelength=2.2, fontsize=7); fig.savefig(FIG / "learning_curves.png"); plt.close(fig)
pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
if "-v" in sys.argv: print(S.round(5).to_string()); print(PW[PW.p_holm < .05].round(5).to_string()); print(VS.round(4).to_string())
