"""Explainability of the gradient-trained VQC-4 (original and scaled encoding), logistic regression and SVM.
Usage: python xai_vqc.py <seed> <out.json>
  pc        exact Shapley values of the four principal components (2^4 coalitions) on the logit / decision value
  families  exact Shapley values of the ten measurement families (mean, error and worst value together; 2^10 coalitions)
  pdp       partial dependence on the first component
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vqc_corrected as v
from math import factorial
P = v.VQC4


def fit(S, y, seed):
    """Same training as vqc_corrected.gradient, returning all parameters."""
    gen = torch.Generator().manual_seed(seed); K, n = 5, len(y["tr"])
    p = (torch.rand(K, P.np_ + 17, generator=gen) * .2 - .1).requires_grad_(); opt = torch.optim.Adam([p], lr=.02, betas=(.9, .99))
    logit = lambda s, p: (P.probs(s, p[:, :-17]) * p[:, None, -17:-1]).sum(-1) + p[:, -1:]
    bce = lambda l, t: torch.nn.functional.binary_cross_entropy_with_logits(l, t.expand_as(l), reduction="none").mean(1)
    for _ in range(60):
        perm = torch.rand(K, n, generator=gen).argsort(1)
        for s in range(0, n, 16):
            i = perm[:, s:s + 16]; loss = bce(logit(S["tr"][i], p), y["tr"][i]).sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return p[[int(bce(logit(S["va"], p), y["va"]).argmin())]].detach()


def shapley(f, X, bg, groups):
    """Exact Shapley values of groups of columns. f: (N, D) -> (N,)."""
    d, n = len(groups), len(X); V = np.empty((2 ** d, n)); G = np.zeros((d, X.shape[1]), bool)
    for i, g in enumerate(groups): G[i, g] = True
    for c in range(2 ** d):
        m = G[[i for i in range(d) if c >> i & 1]].any(0) if c else np.zeros(X.shape[1], bool)
        V[c] = f(np.where(m, X[:, None], bg[None]).reshape(-1, X.shape[1])).reshape(n, -1).mean(1)
    size = np.array([bin(c).count("1") for c in range(2 ** d)]); w = [factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)]; out = np.zeros((n, d))
    for i in range(d):
        c0 = np.array([c for c in range(2 ** d) if not c >> i & 1]); out[:, i] = (np.array(w)[size[c0]][:, None] * (V[c0 + 2 ** i] - V[c0])).sum(0)
    return out, float(np.abs(out.sum(1) - (V[-1] - V[0])).max())


def run(seed):
    X, t = v.load_breast_cancer(return_X_y=True); a, te = v.train_test_split(np.arange(569), test_size=.3, random_state=seed, stratify=t); tr, va = v.train_test_split(a, test_size=.3, random_state=seed, stratify=t[a])
    sc = v.StandardScaler().fit(X[tr]); Q = {k: sc.transform(X[i]) for k, i in (("tr", tr), ("va", va), ("te", te))}; pca = v.PCA(4, random_state=0).fit(Q["tr"]); Z = {k: pca.transform(q) for k, q in Q.items()}
    y = {k: torch.tensor(t[i], dtype=torch.float64) for k, i in (("tr", tr), ("va", va), ("te", te))}; top = np.abs(Z["tr"]).max(0); T = y["te"].numpy()
    models = {}
    for arm, s in (("vqc_original", np.ones(4)), ("vqc_scaled", top)):
        p = fit({k: P.encode(torch.tensor(z / s)) for k, z in Z.items()}, y, seed)
        def f(z, p=p, s=s):
            with torch.no_grad(): return np.concatenate([((P.probs(P.encode(torch.tensor(b / s)), p[:, :-17]) * p[:, None, -17:-1]).sum(-1) + p[:, -1:])[0].numpy() for b in np.array_split(z, max(1, len(z) // 8192))])
        models[arm] = f
    lr = v.LogisticRegression().fit(Z["tr"], t[tr]); sv = v.SVC().fit(Z["tr"], t[tr]); models["lr"], models["svm"] = lr.decision_function, sv.decision_function
    rng = np.random.default_rng([seed, 33]); ix = rng.choice(len(te), 40, replace=False); bi = rng.choice(len(tr), 24, replace=False); grid = np.linspace(-10, 14, 97); fam = [[i, i + 10, i + 20] for i in range(10)]; out = {}
    for name, f in models.items():
        pc, e1 = shapley(f, Z["te"][ix], Z["tr"][bi], [[i] for i in range(4)])
        fm, e2 = shapley(lambda q, f=f: f(pca.transform(q)), Q["te"][ix], Q["tr"][bi], fam)
        pdp = [float(np.mean(f(np.column_stack([np.full(len(tr), g), Z["tr"][:, 1:]])))) for g in grid]
        out[name] = dict(acc=float(((f(Z["te"]) >= 0) == T).mean()), pc=pc.tolist(), families=fm.tolist(), pdp=pdp, completeness_error=max(e1, e2))
    return dict(seed=seed, grid=grid.tolist(), pc1_test=Z["te"][ix, 0].tolist(), models=out)


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
