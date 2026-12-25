"""Adjustment 4. Ablation of the evolutionary search, same search space and budget (72 trained candidates).
  fixed   : no search (phi = 0.7, beta = 1, all units active)                 -> taken from ext_<act>_<seed>.json
  params  : NSGA-II over (phi, beta) with the mask fixed to all units active
  mask    : NSGA-II over the mask with phi = 0.7, beta = 1 fixed
  joint   : NSGA-II over (phi, beta, mask), identical to gennq_corrected.evolve (checked), plus its knee solution
  random  : 72 individuals drawn from the initial distribution, best validation score
  single  : same operators, single objective (validation score), elitist (mu + lambda) tournament selection
The individual with the best validation score is retrained for 200 epochs (same stream as ext 'evolved').
Usage: python ablation.py <activation> <seed> <out.json>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, random, time, numpy as np, torch
from common import TASKS, data, train, ext, G
from deap import tools
creator, PHI, BETA = G.creator, G.PHI, G.BETA


def search(act, dims, parts, seed, task, mode):
    h = dims[1]; random.seed(f"ga-{task}-{seed}"); rnd = random
    gen = torch.Generator().manual_seed(1000 * seed + list(TASKS).index(task)); n_eval = [0]
    def new():
        i = creator.Ind([rnd.uniform(*PHI), rnd.uniform(*BETA)] + [int(rnd.random() > .2) for _ in range(h)])
        if mode == "params": i[2:] = [1] * h
        if mode == "mask": i[0], i[1] = .7, 1.
        return i
    def evaluate(inds):
        f = train(act, dims, parts, [i[0] for i in inds], [i[1] for i in inds], [i[2:] for i in inds], 10, gen); n_eval[0] += len(inds)
        for i, v in zip(inds, f): i.fitness.values = (-v, 1 - sum(i[2:]) / h)
    clip = lambda v, r: max(r[0], min(r[1], v))
    def mate(a, b):
        for i, r in ((0, PHI), (1, BETA)):
            m = (a[i] + b[i]) / 2
            if rnd.random() >= .5: m += rnd.uniform(-.05, .05)
            a[i] = clip(m, r)
        c = rnd.randint(2, len(a) - 1); a[c:], b[c:] = b[c:], a[c:]
    def mutate(a):
        if rnd.random() < .7: a[0] = clip(a[0] + rnd.uniform(-.1, .1), PHI)
        if rnd.random() < .7: a[1] = clip(a[1] + rnd.uniform(-.2, .2), BETA)
        for i in range(2, len(a)):
            if rnd.random() < .05: a[i] = 1 - a[i]
    def fix(i):
        if mode == "params": i[2:] = [1] * h
        if mode == "mask": i[0], i[1] = .7, 1.
    if mode == "random":
        pop = [new() for _ in range(72)]
        for s in range(0, 72, 12): evaluate(pop[s:s + 12])
        return min(pop, key=lambda i: i.fitness.values[0]), pop, n_eval[0]
    pop = [new() for _ in range(12)]; evaluate(pop)
    pop = tools.selNSGA2(pop, 12) if mode != "single" else pop
    for _ in range(5):
        sel = tools.selTournamentDCD(pop, 12) if mode != "single" else tools.selTournament(pop, 12, tournsize=2, fit_attr="fitness")
        off = [creator.Ind(i) for i in sel]
        for a, b in zip(off[::2], off[1::2]):
            if rnd.random() <= .8: mate(a, b)
            mutate(a)
        for i in off: fix(i)
        evaluate(off)
        pop = tools.selNSGA2(pop + off, 12) if mode != "single" else sorted(pop + off, key=lambda i: i.fitness.values[0])[:12]
    return min(pop, key=lambda i: i.fitness.values[0]), pop, n_eval[0]


def knee(pop):
    F = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    a = np.array([[-i.fitness.values[0], i.fitness.values[1]] for i in F]); lo, hi = a.min(0), a.max(0); z = (a - lo) / np.where(hi > lo, hi - lo, 1)
    return F[int(np.argmin(((1 - z) ** 2).sum(1)))], F


def run(act, seed):
    rows = []
    for k, (task, dims) in enumerate(TASKS.items()):
        parts, h, sg = data(task, seed), dims[1], (1 if dims[3] == "clf" else -1); e = ext(act, seed)
        for mode in ("params", "mask", "joint", "random", "single"):
            if mode == "params" and act in ("tanh", "relu", "gelu"): continue
            t0 = time.time(); best, pop, ne = search(act, dims, parts, seed, task, mode); ts = time.time() - t0
            cands = [("best", best)]
            if mode == "joint":
                kn, F = knee(pop); cands.append(("knee", kn))
            for lab, ind in cands:
                gen = torch.Generator().manual_seed((777000 if lab == "best" else 999000) + 10 * seed + k); t1 = time.time()
                val, test = train(act, dims, parts, [ind[0]], [ind[1]], [ind[2:]], 200, gen, keep=True); tf = time.time() - t1
                r = dict(activation=act, seed=seed, task=task, mode=mode, pick=lab, phi=ind[0], beta=ind[1], sparsity=1 - sum(ind[2:]) / h, n_trained=ne, search_seconds=ts, final_seconds=tf)
                for B in (20, 60, 200):
                    i = int(np.argmax(val[:B])); r.update({f"val{B}": sg * val[i], f"test{B}": sg * test[i]})
                if mode == "joint":
                    r["front"] = [[-i.fitness.values[0] * sg, i.fitness.values[1]] for i in F]
                    if lab == "best": r["matches_ext"] = bool(abs(r["test200"] - e[task, "evolved"]["test200"]) < 1e-9 and abs(ind[1] - e[task, "evolved"]["beta"]) < 1e-12)
                rows.append(r)
    return rows


if __name__ == "__main__":
    json.dump(run(sys.argv[1], int(sys.argv[2])), open(sys.argv[3], "w"))
