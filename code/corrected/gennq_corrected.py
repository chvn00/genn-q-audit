"""GENN-Q under the corrected protocol (train / validation / test).

What differs from code/original/gennq_*.py
  1. Three disjoint partitions. NSGA-II fitness and checkpoint choice see only
     VALIDATION; every reported number comes from TEST, read once.
  2. Scalers are fitted on TRAIN only; CartPole is split by whole episodes.
  3. Independent random streams for data, weight initialisation/shuffling and
     the evolutionary search, so all activations of one seed share the same data.
  4. The final network is trained once for 60 epochs; the 20-epoch result is the
     best-validation checkpoint among its first 20 epochs.
Kept: architecture, population 12, 5 generations, 10-epoch fitness proxy, Adam
1e-3, batch 64, and the original variation operators (crossover p=0.8; mutation
always applied to the first child of each pair: the original `mutpb` was never used).

Usage: python gennq_corrected.py <activation> <seed> <out.json>
"""
import json, math, random, sys, time, warnings
import numpy as np
import torch
from deap import base, creator, tools
from sklearn.datasets import load_iris
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from activations import activation

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
TASKS = {"iris": (4, 16, 3, "clf"), "mg": (12, 32, 1, "reg"), "cartpole_bc": (4, 24, 2, "clf")}
ACTS = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu"]
PHI, BETA = (0.0, math.pi / 2), (0.2, 3.0)
creator.create("Fit", base.Fitness, weights=(-1.0, 1.0))
creator.create("Ind", list, fitness=creator.Fit)


def data(task, seed):
    rng = np.random.default_rng([seed, 101])
    if task == "iris":
        X, y = load_iris(return_X_y=True)
        p = rng.permutation(150); tr, va, te = p[:90], p[90:120], p[120:]
    elif task == "mg":
        x = np.zeros(1500 + 18); x[:18] = 1.2
        for t in range(17, 1517):
            x[t + 1] = x[t] + 0.2 * x[t - 17] / (1 + x[t - 17] ** 10) - 0.1 * x[t]
        s = x[18:]; n = len(s) - 12
        tr, va, te = np.split(np.arange(n), [int(.6 * n), int(.8 * n)])
        lo, hi = s[:tr[-1] + 13].min(), s[:tr[-1] + 13].max(); s = (s - lo) / (hi - lo)
        X, y = np.stack([s[i:i + 12] for i in range(n)]), s[12:]
    else:
        import gymnasium as gym
        env, X, y, ep = gym.make("CartPole-v1"), [], [], []
        for e, es in enumerate(rng.choice(10001, 60, replace=False)):
            s, _ = env.reset(seed=int(es))
            for _ in range(200):
                a = int(s[2] + 0.5 * s[3] > 0)
                X.append(s); y.append(a); ep.append(e)
                s, _, d, tr_, _ = env.step(a)
                if d or tr_:
                    break
        X, y, ep = np.array(X), np.array(y), np.array(ep)
        tr, va, te = (np.flatnonzero((ep >= a) & (ep < b)) for a, b in ((0, 36), (36, 48), (48, 60)))
    if task != "mg":
        X = (X - X[tr].mean(0)) / X[tr].std(0)
    ty = torch.float32 if task == "mg" else torch.long
    return [(torch.tensor(X[i], dtype=torch.float32), torch.tensor(y[i], dtype=ty)) for i in (tr, va, te)]


def train(act, dims, parts, phi, beta, mask, epochs, gen, keep=False, capture=None):
    """Train K independent networks side by side (summed losses, so gradients and
    Adam updates are exactly those of K separate runs)."""
    (d, h, o, kind), K = dims, len(phi)
    phi, beta, mask = (torch.tensor(np.array(v), dtype=torch.float32) for v in (phi, beta, mask))
    P = [torch.empty(s).uniform_(-b, b, generator=gen) for s, b in
         (((K, d, h), d ** -.5), ((K, 1, h), d ** -.5), ((K, h, o), h ** -.5), ((K, 1, o), h ** -.5))]
    for p in P:
        p.requires_grad_()
    opt = torch.optim.Adam(P, lr=1e-3)

    def net(X):
        a = activation(act, torch.baddbmm(P[1], X, P[0]), phi, beta) * mask.unsqueeze(1)
        return torch.baddbmm(P[3], a, P[2])

    def score(part):
        X, y = part
        with torch.no_grad():
            out = net(X.expand(K, -1, -1))
            return (out.argmax(-1) == y).float().mean(1) if kind == "clf" else -((out[..., 0] - y) ** 2).mean(1)

    (X, y), n = parts[0], len(parts[0][0])
    val, test = [], []
    for _ in range(epochs):
        perm = torch.rand(K, n, generator=gen).argsort(1)
        for s in range(0, n, 64):
            idx = perm[:, s:s + 64]; out = net(X[idx]); yb = y[idx]
            loss = (torch.nn.functional.cross_entropy(out.reshape(-1, o), yb.reshape(-1)) if kind == "clf"
                    else ((out[..., 0] - yb) ** 2).mean()) * K
            opt.zero_grad(); loss.backward(); opt.step()
        val.append(score(parts[1]))
        if capture is not None and (len(val) == 1 or val[-1][0] > max(v[0] for v in val[:-1])):
            capture[:] = [p.detach()[0].clone() for p in P]  # weights at the best-validation epoch (first network)
        if keep:
            test.append(score(parts[2]))
    val = torch.stack(val)
    return (val[:, 0].tolist(), torch.stack(test)[:, 0].tolist()) if keep else val.max(0).values.tolist()


def evolve(act, dims, parts, seed, task):
    h = dims[1]; random.seed(f"ga-{task}-{seed}"); rnd = random
    gen = torch.Generator().manual_seed(1000 * seed + list(TASKS).index(task))
    new = lambda: creator.Ind([rnd.uniform(*PHI), rnd.uniform(*BETA)] + [int(rnd.random() > .2) for _ in range(h)])

    def evaluate(inds):
        f = train(act, dims, parts, [i[0] for i in inds], [i[1] for i in inds], [i[2:] for i in inds], 10, gen)
        for i, v in zip(inds, f):
            i.fitness.values = (-v, 1 - sum(i[2:]) / h)

    clip = lambda v, r: max(r[0], min(r[1], v))

    def mate(a, b):
        for i, r in ((0, PHI), (1, BETA)):
            m = (a[i] + b[i]) / 2
            if rnd.random() >= .5:
                m += rnd.uniform(-.05, .05)
            a[i] = clip(m, r)
        c = rnd.randint(2, len(a) - 1); a[c:], b[c:] = b[c:], a[c:]

    def mutate(a):
        if rnd.random() < .7: a[0] = clip(a[0] + rnd.uniform(-.1, .1), PHI)
        if rnd.random() < .7: a[1] = clip(a[1] + rnd.uniform(-.2, .2), BETA)
        for i in range(2, len(a)):
            if rnd.random() < .05: a[i] = 1 - a[i]

    pop = [new() for _ in range(12)]; evaluate(pop); pop = tools.selNSGA2(pop, 12)
    for _ in range(5):
        off = [creator.Ind(i) for i in tools.selTournamentDCD(pop, 12)]
        for a, b in zip(off[::2], off[1::2]):
            if rnd.random() <= .8: mate(a, b)
            mutate(a)
        evaluate(off); pop = tools.selNSGA2(pop + off, 12)
    return min(pop, key=lambda i: i.fitness.values[0])


def run(act, seed, tasks=TASKS):
    rows = []
    for task in tasks:
        t0, dims, parts = time.time(), TASKS[task], data(task, seed)
        best = evolve(act, dims, parts, seed, task)
        gen = torch.Generator().manual_seed(777000 + 10 * seed + list(TASKS).index(task))
        val, test = train(act, dims, parts, [best[0]], [best[1]], [best[2:]], 60, gen, keep=True)
        r = dict(activation=act, seed=seed, task=task, phi=best[0], beta=best[1],
                 sparsity=1 - sum(best[2:]) / dims[1], n_test=len(parts[2][0]))
        for B in (20, 60):
            e = int(np.argmax(val[:B])); sg = 1 if dims[3] == "clf" else -1
            r.update({f"val{B}": sg * val[e], f"test{B}": sg * test[e], f"epoch{B}": e + 1})
        rows.append(dict(r, val_curve=val, test_curve=test, seconds=time.time() - t0))
    return rows


if __name__ == "__main__":
    json.dump(run(sys.argv[1], int(sys.argv[2])), open(sys.argv[3], "w"))
