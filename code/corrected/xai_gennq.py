"""Explainability of the evolved GENN-Q networks (200 epochs). Usage: python xai_gennq.py <seed> <out.json>
Networks are retrained with the stored genes and the same random stream, so they are those of ext_<activation>_<seed>.json
(checked through the test score). For each activation and task:
  shapley  exact interventional Shapley values (all 2^d coalitions), background of training samples
  ig       integrated gradients, baseline = training mean, 64 midpoint steps
  fidelity performance when the 1..d most relevant features of each sample are replaced (vs. random and reverse order)
  sanity   rank correlation with the attributions of the same network with re-initialised weights
  units    loss increase when each active hidden unit is silenced; monotone operation of periodic units
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
from math import factorial
from activations import activation
from gennq_corrected import TASKS, data, train
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "..", "data", "seed_results")
ACTS = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu", "sine", "ptanh", "pgelu"]


def shapley(f, X, bg):
    """f: (N, d) -> (N, o). Returns (n, d, o), base value and the largest completeness error."""
    n, d = X.shape; M = 2 ** d; bits = ((torch.arange(M)[:, None] >> torch.arange(d)) & 1).bool(); V = []
    for c in torch.split(bits, 128):
        Z = torch.where(c[:, None, None, :], X[None, :, None, :], bg[None, None]); V.append(f(Z.reshape(-1, d)).reshape(len(c), n, len(bg), -1).mean(2).double())
    V = torch.cat(V); size = bits.sum(1); w = torch.tensor([factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)], dtype=torch.float64)
    P = torch.stack([(w[size[~bits[:, i]]][:, None, None] * (V[torch.arange(M)[~bits[:, i]] + 2 ** i] - V[~bits[:, i]])).sum(0) for i in range(d)], 1)
    return P, V[0], float((P.sum(1) - (V[-1] - V[0])).abs().max())


def perf(out, y, kind): return float((out.argmax(1) == y).float().mean()) if kind == "clf" else float(((out[:, 0] - y) ** 2).mean())


def rho(a, b): return float(np.mean([spearmanr(p, q).statistic for p, q in zip(a, b) if p.std() > 0 and q.std() > 0]))


def run(seed):
    rows = []
    for act in ACTS:
        ext = {(r["task"], r["arm"]): r for r in json.load(open(f"{RES}/ext_{act}_{seed}.json"))}
        for k, (task, dims) in enumerate(TASKS.items()):
            d, h, o, kind = dims; parts = data(task, seed); r = ext[task, "evolved"]; W = []
            gen = torch.Generator().manual_seed(777000 + 10 * seed + k)
            train(act, dims, parts, [r["phi"]], [r["beta"]], [r["mask"]], 200, gen, keep=True, capture=W)
            phi, beta, m = torch.tensor([r["phi"]], dtype=torch.float32), torch.tensor([r["beta"]], dtype=torch.float32), torch.tensor(r["mask"], dtype=torch.float32)

            def net(X, W=W, mask=m): return (activation(act, (X @ W[0] + W[1])[None], phi, beta)[0] * mask) @ W[2] + W[3]
            Xt, yt = parts[2]; score = perf(net(Xt), yt, kind); assert abs(score - r["test200"]) < 1e-6 * max(1, abs(score)) + 1e-7, (act, task, score, r["test200"])
            rng = np.random.default_rng([seed, 31]); ix = rng.choice(len(Xt), min(60, len(Xt)), replace=False); X, y = Xt[ix], yt[ix]; bg = parts[0][0][rng.choice(len(parts[0][0]), 32, replace=False)]
            # explained output: centred logits (Iris), logit difference right - left (CartPole), prediction (Mackey-Glass)
            head = {"iris": lambda z: z - z.mean(1, keepdim=True), "cartpole_bc": lambda z: (z[:, 1:] - z[:, :1]), "mg": lambda z: z}[task]
            f = lambda Z, W=W: head(net(Z, W))
            S, _, err = shapley(f, X, bg); A = S.abs().mean(2).numpy(); glob = A.mean(0) / A.mean()/d
            base = parts[0][0].mean(0, keepdim=True); G = []
            for c in range(S.shape[2]):
                g = 0
                for t in (torch.arange(64) + .5) / 64:
                    Z = (base + t * (X - base)).requires_grad_(); g = g + torch.autograd.grad(f(Z)[:, c].sum(), Z)[0] / 64
                G.append((g * (X - base)).detach())
            IG = torch.stack(G, 2).double(); agree = float(np.corrcoef(S.flatten().numpy(), IG.flatten().numpy())[0, 1])
            order = np.argsort(-A, 1); fid = {}
            for name, O in (("top", order), ("random", np.stack([rng.permutation(d) for _ in X])), ("bottom", order[:, ::-1].copy())):
                cur = []
                for q in range(d + 1):
                    Z = X[:, None].repeat(1, len(bg), 1).clone(); mk = torch.zeros(len(X), d, dtype=torch.bool)
                    for i in range(len(X)): mk[i, O[i, :q].tolist()] = True
                    Z = torch.where(mk[:, None], bg[None], Z); cur.append(perf(net(Z.reshape(-1, d)), y.repeat_interleave(len(bg)), kind))
                fid[name] = cur
            g2 = torch.Generator().manual_seed(seed); R = [torch.empty_like(w).uniform_(-float(w.abs().max()), float(w.abs().max()), generator=g2) for w in W]
            SR, _, _ = shapley(lambda Z: f(Z, R), X, bg); sanity = rho(A, SR.abs().mean(2).numpy())
            out = dict(activation=act, seed=seed, task=task, score=score, importance=glob.tolist(), completeness_error=err, ig_corr=agree, fidelity=fid, sanity=sanity)
            if task == "cartpole_bc":  # the cloned rule is known: theta + 0.5 theta_dot (standardised inputs)
                mu, sd = raw_stats(seed); w = torch.tensor([0, 0, sd[2], .5 * sd[3]], dtype=torch.float64); T = (X.double() - bg.double().mean(0)) * w
                out.update(true_importance=(T.abs().mean(0) / T.abs().mean(0).sum()).tolist(), truth_corr=float(np.corrcoef(S[:, :, 0].flatten().numpy(), T.flatten().numpy())[0, 1]))
                # test states whose features are permuted independently: same marginals, correlations broken
                Zp = torch.stack([Xt[rng.permutation(len(Xt)), i] for i in range(d)], 1); rule = torch.tensor(Zp[:, 2].numpy() * sd[2] + mu[2] + .5 * (Zp[:, 3].numpy() * sd[3] + mu[3]) > 0)
                out["permuted_rule_accuracy"] = float((net(Zp).argmax(1) == rule.long()).float().mean())
            # hidden units
            z = Xt @ W[0] + W[1]; act_u = [j for j in range(h) if r["mask"][j]]; inc = []
            for j in act_u:
                m2 = m.clone(); m2[j] = 0; s2 = perf(net(Xt, mask=m2), yt, kind); inc.append((s2 - score) if kind == "reg" else (score - s2))
            out.update(unit=act_u, unit_increase=inc, score_units=score)
            a = {"single": 2 * phi + beta * z, "entangled2": 2 * phi + beta * z, "entangled3": 2 * phi + beta * z, "sine": beta * z + phi - np.pi / 2}.get(act)
            if a is not None:
                lo, hi = a.quantile(.01, 0)[act_u], a.quantile(.99, 0)[act_u]; out["monotone_units"] = float((torch.floor(lo / np.pi) == torch.floor(hi / np.pi)).float().mean()); out["phase_range"] = float((hi - lo).median() / np.pi)
            rows.append(out)
    return rows


_c = {}
def raw_stats(seed):
    """Means and standard deviations of the raw CartPole training states, to express the rule in standardised units."""
    import gymnasium as gym
    if seed in _c: return _c[seed]
    rng = np.random.default_rng([seed, 101]); env = gym.make("CartPole-v1"); X = []
    for es in rng.choice(10001, 60, replace=False)[:36]:
        s, _ = env.reset(seed=int(es))
        for _ in range(200):
            X.append(s); s, _, dn, tr, _ = env.step(int(s[2] + .5 * s[3] > 0))
            if dn or tr: break
    _c[seed] = np.array(X).mean(0), np.array(X).std(0); return _c[seed]


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
