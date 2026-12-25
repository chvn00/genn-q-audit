"""Adjustments 3 and 9. Closed-loop evaluation of the cloned CartPole controllers and further explainability checks.
The ten evolved networks of each seed are retrained exactly as in ext_<activation>_<seed>.json (checked through the
test score) and the weights at the best-validation epoch are kept. Each network and the rule theta + 0.5 theta_dot > 0
are run in a vectorised copy of Gymnasium's CartPole-v1 (checked against gymnasium.make), 100 episodes of up to
500 steps per condition, with common random numbers (same initial states and the same noise draws for all controllers).
Usage: python cartpole.py <seed> <out.json>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys, os, json, numpy as np, torch
from common import TASKS, data, ext, train, activation, COR
sys.path.insert(0, COR)
from xai_gennq import shapley, raw_stats
ACTS = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu", "sine", "ptanh", "pgelu"]
TH = 12 * 2 * np.pi / 360
CONDS = [("nominal", 1)] + [("wide_init", 1)] + [("noise", k) for k in (.1, .2, .4, .8)] + [("push", f) for f in (10, 20, 30, 40)] + \
        [("pole_length", f) for f in (.5, .75, 1.25, 1.5)] + [("cart_mass", f) for f in (.5, .75, 1.25, 1.5)]


def simulate(policy, cond, level, n=100, steps=500, sd=None, collect=False):
    """policy: (n,4) raw observation -> (n,) action in {0,1}. Returns steps survived per episode (and visited true states)."""
    rng = np.random.default_rng([CONDS.index((cond, level)), 2026])
    lo = .15 if cond == "wide_init" else .05; s = rng.uniform(-lo, lo, (n, 4))
    mc = 1.0 * (level if cond == "cart_mass" else 1); mp = .1; L = .5 * (level if cond == "pole_length" else 1); tot = mc + mp; pml = mp * L
    alive = np.ones(n, bool); T = np.zeros(n, int); vis = []
    noise = rng.normal(0, 1, (steps, n, 4)) * (level * sd if cond == "noise" else 0)
    push = rng.choice([-1., 1.], (steps, n)) * (level if cond == "push" else 0) * ((np.arange(steps) % 50) == 25)[:, None]
    for t in range(steps):
        a = policy(s + noise[t]); F = np.where(a == 1, 10., -10.) + push[t]
        if collect: vis.append(s[alive].copy())
        x, xd, th, thd = s.T; c, si = np.cos(th), np.sin(th)
        tmp = (F + pml * thd ** 2 * si) / tot; tha = (9.8 * si - c * tmp) / (L * (4 / 3 - mp * c ** 2 / tot)); xa = tmp - pml * tha * c / tot
        s = np.stack([x + .02 * xd, xd + .02 * xa, th + .02 * thd, thd + .02 * tha], 1)
        T += alive; alive &= ~((np.abs(s[:, 0]) > 2.4) | (np.abs(s[:, 2]) > TH))
        if not alive.any(): break
    return (T, np.concatenate(vis)) if collect else T


def check_against_gym(eps=20):
    """Largest one-step difference between this simulator and gymnasium's CartPole-v1, both started from the same state."""
    import gymnasium as gym
    env = gym.make("CartPole-v1"); worst = 0; rule = lambda o: (o[:, 2] + .5 * o[:, 3] > 0).astype(int)
    for e in range(eps):
        o, _ = env.reset(seed=e)
        for _ in range(500):
            s = o[None].astype(float); a = int(rule(s)[0]); o, _, d, tr, _ = env.step(a)
            x, xd, th, thd = s[0]; c, si = np.cos(th), np.sin(th); F = 10. if a else -10.
            tmp = (F + .05 * thd ** 2 * si) / 1.1; tha = (9.8 * si - c * tmp) / (.5 * (4 / 3 - .1 * c ** 2 / 1.1)); xa = tmp - .05 * tha * c / 1.1
            worst = max(worst, np.abs(np.array([x + .02 * xd, xd + .02 * xa, th + .02 * thd, thd + .02 * tha]) - o).max())
            if d or tr: break
    return float(worst)


def run(seed):
    k = list(TASKS).index("cartpole_bc"); dims = TASKS["cartpole_bc"]; parts = data("cartpole_bc", seed); mu, sd = raw_stats(seed)
    Xtr = parts[0][0]; Xt, yt = parts[2]; w = torch.tensor([0, 0, sd[2], .5 * sd[3]], dtype=torch.float64)
    rng = np.random.default_rng([seed, 31]); ix = rng.choice(len(Xt), 60, replace=False); X = Xt[ix]
    rule = lambda o: (o[:, 2] + .5 * o[:, 3] > 0).astype(int)
    out = dict(seed=seed, gym_check=check_against_gym(5) if seed == 1 else None, rule={}, nets={})
    # states visited by the rule under every perturbed condition: physically reachable, mostly outside the training region
    cf = []
    for c, l in CONDS:
        T, V = simulate(rule, c, l, sd=sd, collect=True); out["rule"][f"{c}_{l}"] = T.tolist()
        if c != "nominal": cf.append(V[np.random.default_rng([seed, CONDS.index((c, l))]).choice(len(V), min(300, len(V)), replace=False)])
    cf = np.concatenate(cf); cfs = torch.tensor((cf - mu) / sd, dtype=torch.float32); cf_rule = rule(cf); cf_score = cf[:, 2] + .5 * cf[:, 3]
    test_raw = Xt.numpy() * sd + mu
    for act in ACTS:
        r = ext(act, seed)["cartpole_bc", "evolved"]; W = []
        gen = torch.Generator().manual_seed(777000 + 10 * seed + k)
        train(act, dims, parts, [r["phi"]], [r["beta"]], [r["mask"]], 200, gen, keep=True, capture=W)
        ph, be, m = torch.tensor([r["phi"]], dtype=torch.float32), torch.tensor([r["beta"]], dtype=torch.float32), torch.tensor(r["mask"], dtype=torch.float32)
        net = lambda Z, W=W: (activation(act, (Z @ W[0] + W[1])[None], ph, be)[0] * m) @ W[2] + W[3]
        with torch.no_grad():
            score = float((net(Xt).argmax(1) == yt).float().mean()); assert abs(score - r["test200"]) < 1e-6, (act, score, r["test200"])
            pol = lambda o: net(torch.tensor((o - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
            d = dict(test=score, closed={})
            for c, l in CONDS: d["closed"][f"{c}_{l}"] = simulate(pol, c, l, sd=sd).tolist()
            # binary and continuous agreement with the rule on reachable counterfactual states and on test states
            lg = net(cfs); d["cf_action_agree"] = float(((lg[:, 1] > lg[:, 0]).int().numpy() == cf_rule).mean())
            from scipy.stats import spearmanr
            d["cf_score_spearman"] = float(spearmanr((lg[:, 1] - lg[:, 0]).numpy(), cf_score).statistic)
            lt = net(Xt); d["test_score_spearman"] = float(spearmanr((lt[:, 1] - lt[:, 0]).numpy(), test_raw[:, 2] + .5 * test_raw[:, 3]).statistic)
            d["cf_n"] = len(cf)
        f = lambda Z, W=W: (lambda z: z[:, 1:] - z[:, :1])(net(Z, W))
        fb = lambda Z, W=W: (lambda z: (z[:, 1:] > z[:, :1]).float())(net(Z, W))
        def tcorr(S, Xs, bg): T_ = (Xs.double() - bg.double().mean(0)) * w; return float(np.corrcoef(S[:, :, 0].flatten().numpy(), T_.flatten().numpy())[0, 1])
        # background size and selection
        bs = {}
        for B in (8, 16, 32, 64, 128):
            for rep in range(3):
                bg = Xtr[np.random.default_rng([seed, 41, B, rep]).choice(len(Xtr), B, replace=False)]
                S, _, _ = shapley(f, X, bg); A = S.abs().mean(2).mean(0).numpy(); bs[f"{B}_{rep}"] = dict(share=(A / A.sum()).tolist(), truth_corr=tcorr(S, X, bg))
        d["background"] = bs
        bg = Xtr[np.random.default_rng([seed, 31]).choice(len(Xtr), 32, replace=False)]
        # binary output (decision) instead of the continuous logit difference; the rule's decision as reference
        S, _, _ = shapley(fb, X, bg); Sr, _, _ = shapley(lambda Z: ((Z.double() * w).sum(1, keepdim=True) > 0).float().double(), X, bg)
        d["binary_truth_corr"] = float(np.corrcoef(S.flatten().numpy(), Sr.flatten().numpy())[0, 1]); A = S.abs().mean(2).mean(0).numpy(); d["binary_share"] = (A / A.sum()).tolist()
        # conditional (empirical, Gaussian-kernel) Shapley values: coalition value = weighted mean over the 64 most similar training states
        def cond_shap(fun):
            pool = Xtr.double(); d_ = 4; out_ = torch.zeros(len(X), d_); V = torch.zeros(16, len(X))
            for c in range(16):
                C = [i for i in range(4) if c >> i & 1]
                if not C: V[c] = fun(pool[torch.from_numpy(np.random.default_rng(5).choice(len(pool), 1024, replace=False))].float()).double().mean(); continue
                if len(C) == 4: V[c] = fun(X)[:, 0].double(); continue
                D = ((X.double()[:, None, C] - pool[None, :, C]) ** 2).sum(-1) / len(C); top = D.topk(64, largest=False)
                wt = torch.exp(-top.values / (2 * .1 ** 2)); wt = wt / wt.sum(1, keepdim=True)
                Z = pool[top.indices].clone(); Z[..., C] = X.double()[:, None, C]
                V[c] = (fun(Z.reshape(-1, 4).float()).double().reshape(len(X), 64) * wt).sum(1)
            from math import factorial
            for i in range(4):
                for c in range(16):
                    if c >> i & 1: continue
                    s_ = bin(c).count("1"); out_[:, i] += factorial(s_) * factorial(3 - s_) / 24 * (V[c | 1 << i] - V[c])
            return out_
        with torch.no_grad():
            Cn = cond_shap(lambda Z: f(Z)); Cr = cond_shap(lambda Z: (Z.double() * w).sum(1, keepdim=True))
        An, Ar = Cn.abs().mean(0).numpy(), Cr.abs().mean(0).numpy()
        d.update(cond_share=(An / An.sum()).tolist(), cond_rule_share=(Ar / Ar.sum()).tolist(), cond_truth_corr=float(np.corrcoef(Cn.flatten().numpy(), Cr.flatten().numpy())[0, 1]))
        # attributions on states visited by the network itself in closed loop (nominal)
        _, Vn = simulate(pol, "nominal", 1, sd=sd, collect=True); Xc = torch.tensor((Vn[np.random.default_rng([seed, 43]).choice(len(Vn), 60, replace=False)] - mu) / sd, dtype=torch.float32)
        S, _, _ = shapley(f, Xc, bg); d["closed_loop_truth_corr"] = tcorr(S, Xc, bg); A = S.abs().mean(2).mean(0).numpy(); d["closed_loop_share"] = (A / A.sum()).tolist()
        out["nets"][act] = d
    return out


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
