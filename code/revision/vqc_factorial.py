"""Adjustment 5. 2x2 factorial design of the two VQC corrections, gradient-trained VQC-4, same partitions,
initialisations, circuit and readout. Optimizer 'original' = learning rate 0, which reproduces defect D1
(parameters never move, the restart with the lowest validation loss is kept); 'corrected' = Adam 0.02.
Encoding 'original' = pi z; 'scaled' = components divided by their largest training magnitude.
Usage: python vqc_factorial.py <seed> <out.json>"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "corrected"))
import vqc_corrected as v
from sklearn.metrics import f1_score
P4 = v.VQC4


def gradient(S, y, seed, lr):
    gen = torch.Generator().manual_seed(seed); K, n = 5, len(y["tr"])
    P = (torch.rand(K, P4.np_ + 17, generator=gen) * .2 - .1).requires_grad_(); P0 = P.detach().clone()
    opt = torch.optim.Adam([P], lr=lr, betas=(.9, .99))
    logit = lambda s, P: (P4.probs(s, P[:, :-17]) * P[:, None, -17:-1]).sum(-1) + P[:, -1:]
    bce = lambda l, t: torch.nn.functional.binary_cross_entropy_with_logits(l, t.expand_as(l), reduction="none").mean(1)
    for _ in range(60):
        perm = torch.rand(K, n, generator=gen).argsort(1)
        for s in range(0, n, 16):
            i = perm[:, s:s + 16]; loss = bce(logit(S["tr"][i], P), y["tr"][i]).sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        b = int(bce(logit(S["va"], P), y["va"]).argmin())
        return (logit(S["te"], P)[b] >= 0).int().numpy(), float((P[b] - P0[b]).abs().mean()), float((P - P0).abs().max())


def run(seed):
    X, t = v.load_breast_cancer(return_X_y=True); a, te = v.train_test_split(np.arange(569), test_size=.3, random_state=seed, stratify=t)
    tr, va = v.train_test_split(a, test_size=.3, random_state=seed, stratify=t[a]); sc = v.StandardScaler().fit(X[tr])
    pca = v.PCA(4, random_state=0).fit(sc.transform(X[tr])); Z = {k: pca.transform(sc.transform(X[i])) for k, i in (("tr", tr), ("va", va), ("te", te))}
    y = {k: torch.tensor(t[i], dtype=torch.float64) for k, i in (("tr", tr), ("va", va), ("te", te))}; T = y["te"].numpy(); top = np.abs(Z["tr"]).max(0); out = []
    for enc in ("original", "scaled"):
        S = {k: P4.encode(torch.tensor(z / top if enc == "scaled" else z)) for k, z in Z.items()}
        for opt, lr in (("original", 0.0), ("corrected", .02)):
            p, upd, updmax = gradient(S, y, seed, lr)
            out.append(dict(seed=seed, encoding=enc, optimizer=opt, acc=float((p == T).mean()), f1=float(f1_score(T, p)), mean_abs_update=upd, max_abs_update=updmax, constant=bool(len(set(p)) == 1)))
    return out


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
