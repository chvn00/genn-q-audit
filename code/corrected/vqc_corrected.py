"""Variational quantum classifiers on Breast Cancer Wisconsin, corrected protocol.

Same circuits as the original scripts (checked against PennyLane in check_circuits):
  VQC-4 : 4 qubits, PCA(4), RX(pi x)RZ(pi x/2) encoding, 6 layers of RX RY RZ + CNOT ring (72 parameters)
  VQC-2 : 2 qubits, PCA(2), RX(pi x) encoding, 2 layers of RX RY RZ + one CNOT (12 parameters)
What differs from code/original
  1. The gradient optimiser really updates the parameters. In fina_ia_20252.py they were
     plain NumPy arrays, which PennyLane treats as non-trainable, so Adam returned them unchanged.
  2. Train / validation / test are disjoint (restarts were chosen on a subset of the training data).
  3. NSGA-II fitness: readout fitted on TRAIN, scored on VALIDATION (it was fitted AND scored on test).
  4. 30 seeds; each seed sets the split and, through separate streams, initialisation and search.
  5. Extra arm "scaled": principal components divided by their largest training magnitude, so that
     encoding angles stay within [-pi, pi] instead of wrapping around several times.

Usage: python vqc_corrected.py <seed> <out.json>
"""
import json, math, random, sys, warnings
import numpy as np
import torch
from deap import base, creator, tools
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
creator.create("Fit2", base.Fitness, weights=(-1.0, -1.0))
creator.create("Ind2", list, fitness=creator.Fit2)


class Circuit:
    def __init__(self, nq, layers, rz, ring):
        self.nq, self.layers, self.rz, self.np_ = nq, layers, rz, layers * nq * 3
        perm = torch.arange(2 ** nq)
        for c, t in ([(i, (i + 1) % nq) for i in range(nq)] if ring else [(i, i + 1) for i in range(nq - 1)]):
            i = torch.arange(2 ** nq); ctrl = (i >> (nq - 1 - c)) & 1
            perm = perm[i ^ (ctrl << (nq - 1 - t))]
        self.perm = perm

    @staticmethod
    def rots(a):
        """RZ(a2) RY(a1) RX(a0); a: (..., 3) -> (..., 2, 2)"""
        x, y, z = (a / 2).unbind(-1); cx, sx, cy, sy = x.cos(), x.sin(), y.cos(), y.sin()
        e = torch.polar(torch.ones_like(z), -z)
        return torch.stack([torch.stack([e * torch.complex(cy * cx, sy * sx), e * torch.complex(-sy * cx, -cy * sx)], -1),
                            torch.stack([e.conj() * torch.complex(sy * cx, -cy * sx), e.conj() * torch.complex(cy * cx, -sy * sx)], -1)], -2)

    def encode(self, X):
        th = X * math.pi / 2; one = torch.ones_like(th)
        ph = X * math.pi / 4 if self.rz else 0 * th
        q = torch.stack([torch.complex(th.cos(), 0 * th) * torch.polar(one, -ph),
                         torch.complex(0 * th, -th.sin()) * torch.polar(one, ph)], -1)
        s = q[:, 0]
        for i in range(1, self.nq):
            s = (s.unsqueeze(-1) * q[:, i].unsqueeze(-2)).flatten(1)
        return s

    def probs(self, S, W):
        """S: (B, 2^n) or (K, B, 2^n) encoded states; W: (K, n_params) -> (K, B, 2^n)"""
        K = len(W); R = self.rots(W.view(K, self.layers, self.nq, 3)); s = S
        for l in range(self.layers):
            U = R[:, l, 0]
            for q in range(1, self.nq):
                V = R[:, l, q]; m = U.shape[-1]
                U = (U[:, :, None, :, None] * V[:, None, :, None, :]).reshape(K, 2 * m, 2 * m)
            s = torch.matmul(s, U.transpose(1, 2))[..., self.perm]
        return s.real ** 2 + s.imag ** 2


VQC4, VQC2 = Circuit(4, 6, True, True), Circuit(2, 2, False, False)


def check_circuits(trials=20):
    import pennylane as qml
    rng, worst = np.random.default_rng(0), []
    for C, ring in ((VQC4, True), (VQC2, False)):
        n = C.nq
        @qml.qnode(qml.device("default.qubit", wires=n))
        def ref(x, w):
            for i in range(n):
                qml.RX(x[i] * np.pi, wires=i)
                if C.rz: qml.RZ(x[i] * np.pi / 2, wires=i)
            for l in range(C.layers):
                for i in range(n):
                    for g, a in zip((qml.RX, qml.RY, qml.RZ), w[l, i]): g(a, wires=i)
                for i in range(n if ring else n - 1): qml.CNOT(wires=[i, (i + 1) % n])
            return qml.probs(wires=range(n))
        d = 0
        for _ in range(trials):
            x, w = rng.normal(0, 3, n), rng.uniform(-np.pi, np.pi, C.np_)
            p = C.probs(C.encode(torch.tensor(x)[None]), torch.tensor(w)[None])[0, 0].numpy()
            d = max(d, np.abs(p - np.array(ref(x, w.reshape(C.layers, n, 3)))).max())
        worst.append(d)
    return worst


def gradient(S, y, seed):
    """5 restarts x 60 epochs, Adam 0.02, batch 16, circuit + linear readout trained jointly."""
    gen = torch.Generator().manual_seed(seed); K, n = 5, len(y["tr"])
    P = (torch.rand(K, VQC4.np_ + 17, generator=gen) * .2 - .1).requires_grad_(); P0 = P.detach().clone()
    opt = torch.optim.Adam([P], lr=.02, betas=(.9, .99))
    logit = lambda s, P: (VQC4.probs(s, P[:, :-17]) * P[:, None, -17:-1]).sum(-1) + P[:, -1:]
    bce = lambda l, t: torch.nn.functional.binary_cross_entropy_with_logits(l, t.expand_as(l), reduction="none").mean(1)
    for _ in range(60):
        perm = torch.rand(K, n, generator=gen).argsort(1)
        for s in range(0, n, 16):
            i = perm[:, s:s + 16]
            loss = bce(logit(S["tr"][i], P), y["tr"][i]).sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        b = int(bce(logit(S["va"], P), y["va"]).argmin())
        return P[b, :-17].detach()[None], (logit(S["te"], P)[b] >= 0).int().numpy(), float((P[b] - P0[b]).abs().mean())


def genetic(S, y, rng):
    """Original hand-written GA: population 20, 15 generations, fitness = validation accuracy of the raw
    circuit decision P(last wire = 1) >= 0.5, tournament 3, uniform crossover 0.8, mutation 0.2 / sd 0.1, elitism."""
    dec = lambda s, W: (VQC4.probs(s, torch.tensor(W))[..., 1::2].sum(-1) >= .5).int()
    fit = lambda W: (dec(S["va"], W) == y["va"]).double().mean(1).numpy()
    pop = rng.uniform(-np.pi, np.pi, (20, VQC4.np_))
    for _ in range(15):
        f = fit(pop); new = [pop[f.argmax()].copy()]
        pick = lambda: (lambda i: pop[i[f[i].argmax()]].copy())(rng.integers(0, 20, 3))
        while len(new) < 20:
            a, b = pick(), pick()
            if rng.random() < .8:
                m = rng.random(len(a)) < .5; a, b = np.where(m, a, b), np.where(m, b, a)
            new += [c + rng.normal(0, .1, len(c)) if rng.random() < .2 else c for c in (a, b)]
        pop = np.array(new[:20])
    W = pop[[fit(pop).argmax()]]
    return torch.tensor(W), dec(S["te"], W)[0].numpy()


def readout(C, S, y, W, part, fit_on="tr"):
    f = lambda k: C.probs(S[k], W)[0].detach().numpy()
    return LogisticRegression(max_iter=300, solver="liblinear" if C is VQC2 else "lbfgs").fit(f(fit_on), y[fit_on]).predict(f(part))


def nsga(S, y, seed, leaky):
    """Original NSGA-II (population 24, 10 generations). leaky=True reproduces its fitness call:
    readout fitted and scored on the test partition."""
    rnd = random; rnd.seed(f"vqc-nsga-{seed}"); A = "te" if leaky else "tr"; B = "te" if leaky else "va"
    def ev(i):
        W = torch.tensor([list(i)]); acc = float((readout(VQC2, S, y, W, B, A) == y[B].numpy()).mean())
        i.fitness.values = (1 - acc, sum(map(abs, i)))
    pop = [creator.Ind2(rnd.uniform(-math.pi, math.pi) for _ in range(12)) for _ in range(24)]
    for i in pop: ev(i)
    pop = tools.selNSGA2(pop, 24); front = tools.ParetoFront()
    for _ in range(10):
        off = [creator.Ind2(i) for i in tools.selTournamentDCD(pop, 24)]
        for a, b in zip(off[::2], off[1::2]):
            if rnd.random() < .7: tools.cxTwoPoint(a, b)
        for i in off:
            if rnd.random() < .4:
                p, q, t = rnd.randrange(12), rnd.randrange(12), rnd.gauss(0, .1); u, v = i[p], i[q]
                i[p] = math.cos(t) * u - math.sin(t) * v; i[q] = math.sin(t) * u + math.cos(t) * v
                i[rnd.randrange(12)] += rnd.gauss(0, .05)
            ev(i)
        pop = tools.selNSGA2(pop + off, 24); front.update(pop)
    out = []
    for i in front:
        p = readout(VQC2, S, y, torch.tensor([list(i)]), "te"); t = y["te"].numpy()
        out.append(dict(fitness_acc=1 - i.fitness.values[0], l1=i.fitness.values[1], test_acc=float((p == t).mean()),
                        test_f1=float(f1_score(t, p)), constant=bool(len(set(p)) == 1)))
    return out


def run(seed):
    X, t = load_breast_cancer(return_X_y=True)
    a, te = train_test_split(np.arange(569), test_size=.3, random_state=seed, stratify=t)
    tr, va = train_test_split(a, test_size=.3, random_state=seed, stratify=t[a])
    sc = StandardScaler().fit(X[tr]); pca = PCA(4, random_state=0).fit(sc.transform(X[tr]))
    Z = {k: pca.transform(sc.transform(X[i])) for k, i in (("tr", tr), ("va", va), ("te", te))}
    y = {k: torch.tensor(t[i], dtype=torch.float64) for k, i in (("tr", tr), ("va", va), ("te", te))}
    T, res = y["te"].numpy(), {}
    def rec(name, p, **k): res[name] = dict(acc=float((p == T).mean()), f1=float(f1_score(T, p)), **k)
    rec("majority", np.ones_like(T))
    rec("svm4", SVC().fit(Z["tr"], y["tr"]).predict(Z["te"])); rec("svm2", SVC().fit(Z["tr"][:, :2], y["tr"]).predict(Z["te"][:, :2]))
    rec("lr4", LogisticRegression().fit(Z["tr"], y["tr"]).predict(Z["te"]))
    top = np.abs(Z["tr"]).max(0)
    for arm in ("original", "scaled"):
        S = {k: VQC4.encode(torch.tensor(v / top if arm == "scaled" else v)) for k, v in Z.items()}
        W, p, moved = gradient(S, y, seed); rec(f"grad_{arm}", p, mean_abs_update=moved); rec(f"grad_lr_{arm}", readout(VQC4, S, y, W, "te"))
        W, p = genetic(S, y, np.random.default_rng([seed, 7])); rec(f"ga_{arm}", p); rec(f"ga_lr_{arm}", readout(VQC4, S, y, W, "te"))
        W0 = torch.tensor(np.random.default_rng([seed, 9]).uniform(-np.pi, np.pi, (1, 72))); rec(f"untrained_lr_{arm}", readout(VQC4, S, y, W0, "te"))
        S = {k: VQC2.encode(torch.tensor((v / top if arm == "scaled" else v)[:, :2])) for k, v in Z.items()}
        for leaky in ((True, False) if arm == "original" else (False,)):
            F = nsga(S, y, seed, leaky); b = max(F, key=lambda r: r["fitness_acc"])
            res[f"nsga_{arm}" + ("_leaky" if leaky else "")] = dict(acc=b["test_acc"], f1=b["test_f1"], fitness=b["fitness_acc"], constant=b["constant"], front=F)
    return dict(seed=seed, results=res)


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
