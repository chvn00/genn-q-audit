"""Tables, statistics and figures of the extended experiments (200 epochs, controls with genes, ablation, encoding scale)."""
import json, sys
from itertools import combinations
import numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import analysis as A
from analysis import ROOT, R, FIG, ACTS, NAME, COL, MK, TASK, holm, boot, wil, stats, cell
CTRL = ["sine", "ptanh", "pgelu"]; ALL = ACTS + CTRL; TRIG = ACTS[:4]
NAME.update(sine="Sine (genes)", ptanh="tanh (genes)", pgelu="GELU (genes)"); COL.update(sine="#CC79A7", ptanh="#6B6B6B", pgelu="#6B6B6B"); MK.update(sine="p", ptanh="<", pgelu=">")
raw = [r for f in sorted(R.glob("ext_*.json")) for r in json.load(open(f))]
E = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mask", "val_curve", "test_curve")} for r in raw]); E.to_csv(ROOT / "data" / "gennq_extended_all_runs.csv", index=False)
ev = E[E.arm == "evolved"]; print("extended", len(E), E.seed.nunique(), E.activation.nunique())
chk = ev.merge(A.G, on=["activation", "seed", "task"], suffixes=("", "_o")); print("max |difference| with the first runs, 20/60 epochs:", (chk.test20 - chk.test20_o).abs().max(), (chk.test60 - chk.test60_o).abs().max(), len(chk))


def piv(t, B, acts, arm="evolved"): return E[(E.task == t) & (E.arm == arm)].pivot(index="seed", columns="activation", values=f"test{B}")[acts].dropna()


S, P = [], []
for t in TASK:
    for B in (20, 60, 200):
        X = piv(t, B, ALL); fr = stats.friedmanchisquare(*[X[a].round(9) for a in ACTS])
        for a in ALL: S.append(dict(task=t, epochs=B, activation=a, mean=X[a].mean(), sd=X[a].std(), median=X[a].median(), friedman_chi2=fr.statistic, friedman_p=fr.pvalue))
        for fam, pr in (("main", list(combinations(ACTS, 2))), ("control", [(a, c) for a in TRIG for c in CTRL] + [("sine", "ptanh"), ("sine", "pgelu"), ("ptanh", "tanh"), ("pgelu", "gelu")])):
            ps = [wil(X[a] - X[b]) for a, b in pr]
            for (a, b), p, h in zip(pr, ps, holm(ps)): lo, hi = boot(X[a] - X[b]); P.append(dict(family=fam, task=t, epochs=B, a=a, b=b, diff=(X[a] - X[b]).mean(), lo=lo, hi=hi, p=p, p_holm=h))
S, P = pd.DataFrame(S), pd.DataFrame(P); S.to_csv(ROOT / "data" / "gennq_extended_summary.csv", index=False); P.to_csv(ROOT / "data" / "gennq_extended_pairwise.csv", index=False)
L = []
for a in ALL:
    row = [NAME[a]]
    for t in TASK:
        X = S[(S.task == t) & (S.epochs == 200)].set_index("activation"); X7 = X.loc[ACTS if a in ACTS else CTRL]; b = X7["mean"].idxmin() if t == "mg" else X7["mean"].idxmax(); r = X.loc[a]; k, f = (1e3, 3) if t == "mg" else (1, 4 if t == "cartpole_bc" else 3); z = f"{k*r['mean']:.{f}f}\\pm{k*r.sd:.{f}f}"; row.append(f"$\\mathbf{{{z}}}$" if a == b and a in ACTS else f"${z}$")
    if a == "sine": L.append("\\midrule")
    L.append(" & ".join(row) + r" \\")
(ROOT / "data" / "table_gennq_200.tex").write_text("\n".join(L) + "\n")
D, T = [], []
for B in (20, 200):
    for t in TASK:
        for a in ALL:
            x, y = piv(t, B, ALL)[a], piv(t, B, ALL, "default")[a]; d = x - y; lo, hi = boot(d); D.append(dict(task=t, epochs=B, activation=a, evolved=x.mean(), default=y.mean(), default_sd=y.std(), diff=d.mean(), lo=lo, hi=hi, p=wil(d)))
D = pd.DataFrame(D); D["p_holm"] = D.groupby(["task", "epochs"]).p.transform(lambda p: holm(p)); D.to_csv(ROOT / "data" / "gennq_ablation.csv", index=False)
for a in ALL:
    row = [NAME[a]]
    for t in TASK:
        r = D[(D.task == t) & (D.activation == a) & (D.epochs == 200)].iloc[0]; k, f = (1e3, 3) if t == "mg" else (1, 4 if t == "cartpole_bc" else 3); s = "^{*}" if r.p_holm < .05 else ""; row += [f"${r.evolved*k:.{f}f}$", f"${r.default*k:.{f}f}{s}$"]
    if a == "sine": T.append("\\midrule")
    T.append(" & ".join(row) + r" \\")
(ROOT / "data" / "table_ablation.tex").write_text("\n".join(T) + "\n")
C = pd.DataFrame([r for f in sorted(R.glob("scale_*.json")) for r in json.load(open(f))]); C.drop(columns="cm").to_csv(ROOT / "data" / "vqc_scale_all_runs.csv", index=False)
C["sens_malignant"] = [c[0][0] / sum(c[0]) for c in C.cm]; C["spec_benign"] = [c[1][1] / sum(c[1]) for c in C.cm]
cs = C.groupby("scale")[["acc", "sens_malignant", "spec_benign"]].agg(["mean", "std"]); cs.to_csv(ROOT / "data" / "vqc_scale_summary.csv")

rng = np.random.default_rng(2)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6), gridspec_kw=dict(width_ratios=(1, 1.35)))
z = np.linspace(-3, 3, 600); ax[0].axvspan(-1, 1, color="#CFE3F3", lw=0); ax[0].plot(z, np.sin(np.pi * z / 2) ** 2, color="#D55E00", lw=1.4); ax[0].set_xlabel("encoded component $z$"); ax[0].set_ylabel("$P(|1\\rangle)$"); ax[0].set_title("(a) Encoding folds the data"); ax[0].set_ylim(-.04, 1.25); ax[0].text(0, 1.12, "$|z|\\leq1$", ha="center", fontsize=7)
xs = np.arange(7); g = [C[C.scale == s].acc.values for s in sorted(C.scale.unique())]
for x, v in zip(xs, g): ax[1].scatter(x + rng.uniform(-.14, .14, len(v)), v, s=7, color="#0072B2", alpha=.4, lw=0); ax[1].plot([x - .25, x + .25], [np.median(v)] * 2, color="#0072B2", lw=2)
ax[1].axhline(107 / 171, color="#333", lw=.9, ls=":"); ax[1].text(-.4, 107 / 171 - .012, "majority class", fontsize=7, va="top"); ax[1].set_xticks(xs, ["1/8", "1/4", "1/2", "1", "2", "4", "8"]); ax[1].set_xlabel("largest training angle (multiples of $\\pi$)"); ax[1].set_ylabel("test accuracy"); ax[1].set_title("(b) Gradient-trained VQC-4"); ax[1].set_ylim(.45, 1.02)
fig.tight_layout(); fig.savefig(FIG / "encoding.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7, 2.7)); w = ALL
for X, t in zip(ax, TASK):
    Y = piv(t, 200, w) * (1e3 if t == "mg" else 1)
    for n, a in enumerate(w): X.scatter(n + rng.uniform(-.17, .17, len(Y)), Y[a], s=6, alpha=.4, color=COL[a], marker=MK[a], lw=0); X.plot([n - .32, n + .32], [Y[a].median()] * 2, color=COL[a], lw=2)
    X.axvline(6.5, color="#333", lw=.7, ls=":"); X.set_xticks(range(len(w)), [NAME[a] for a in w], rotation=60, ha="right", fontsize=7); X.set_title(TASK[t]); X.set_ylabel("test MSE ($\\times10^{-3}$)" if t == "mg" else "test accuracy")
ax[1].set_yscale("log"); ax[1].minorticks_off(); ax[1].set_yticks([.03, .1, .3, 1], ["0.03", "0.1", "0.3", "1"])
fig.tight_layout(w_pad=1.4); fig.savefig(FIG / "gennq_200.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7, 2.5))
for X, t in zip(ax, TASK):
    for a in ALL:
        c = np.median([r["test_curve"] for r in raw if r["task"] == t and r["activation"] == a and r["arm"] == "evolved"], 0) * (-1e3 if t == "mg" else 1)
        X.plot(range(1, 201), c, color=COL[a], lw=1.1, marker=MK[a], markevery=(15, 45), ms=3, ls="-" if a in TRIG + ["sine"] else (0, (4, 2)), label=NAME[a])
    for b in (20, 60): X.axvline(b, color="#333", lw=.7, ls=":")
    X.set_title(TASK[t]); X.set_xlabel("epoch"); X.set_ylabel("test MSE ($\\times10^{-3}$)" if t == "mg" else "test accuracy")
ax[1].set_yscale("log"); ax[1].set_yticks([.1, 1, 10], ["0.1", "1", "10"]); ax[1].minorticks_off(); ax[2].set_ylim(.88, 1.002)
fig.tight_layout(); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.15), columnspacing=1.2, handlelength=2.2, fontsize=7); fig.savefig(FIG / "learning_curves.png"); plt.close(fig)

fig, ax = plt.subplots(2, 3, figsize=(7, 3.9), gridspec_kw=dict(height_ratios=(1.25, 1)))
for j, t in enumerate(TASK):
    for a in TRIG + ["sine"]:
        q = ev[(ev.task == t) & (ev.activation == a)]; ax[0, j].scatter(q.phi, q.beta, s=13, color=COL[a], marker=MK[a], alpha=.7, lw=0, label=NAME[a])
    ax[0, j].set_xlim(-.05, 1.62); ax[0, j].set_ylim(.1, 3.1); ax[0, j].set_title(TASK[t]); ax[0, j].set_xlabel("evolved $\\phi$"); ax[0, j].set_ylabel("evolved $\\beta$")
    for n, a in enumerate(ALL):
        q = ev[(ev.task == t) & (ev.activation == a)].sparsity; ax[1, j].scatter(n + rng.uniform(-.17, .17, len(q)), q, s=6, alpha=.4, color=COL[a], marker=MK[a], lw=0); ax[1, j].plot([n - .32, n + .32], [q.median()] * 2, color=COL[a], lw=2)
    ax[1, j].set_xticks(range(10), [NAME[a] for a in ALL], rotation=60, ha="right", fontsize=7); ax[1, j].set_ylabel("mask sparsity"); ax[1, j].set_ylim(-.03, .72)
fig.tight_layout(); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.05), fontsize=7, handletextpad=.2); fig.savefig(FIG / "evolved_genes.png"); plt.close(fig)
if "-v" in sys.argv:
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 30)
    print(S[S.epochs == 200].round(6).to_string()); print(P[(P.epochs == 200) & (P.family == "main") & (P.p_holm < .05)].round(6).to_string()); print(P[P.family == "control"][["task", "epochs", "a", "b", "diff", "p_holm"]].round(6).to_string())
    print(D.round(6).to_string()); print(cs.round(4).to_string()); print(ev.groupby(["task", "activation"])[["phi", "beta", "sparsity"]].median().round(3).to_string())
    print(ev.groupby("task")[["epoch200"]].agg(lambda x: (x >= 195).mean()))
