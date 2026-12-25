"""Forecasting with independent trajectories and stronger baselines (revision of Section 4.13).
Per seed, each task gets its own training trajectory (Lorenz: random initial condition; Mackey-Glass: random initial history;
NARMA10: its own random input sequence). The 60/20/20 chronological partitions of that trajectory give the model selection and
the within-trajectory test. Every model is also evaluated, without retraining, on 10 independent test trajectories of the same
system (new initial conditions or input sequences) and, as an exploratory shift test, on 10 trajectories with changed dynamical
parameters (Lorenz rho 25 and 31, Mackey-Glass tau 16 and 18; NARMA10 has none).
Arms: entangled3, entangled2, prodtanh3, sumcos3, classical, single, ptanh (tanh with genes), tanh, qmlp (ptanh on all
quadratic features) share the search (pop 12 x 5 generations, 10-epoch proxy) and 200 final epochs; nvar and esn get 72
validation-selected configurations; persistence and linear_ar are closed form.
Usage: python forecast2.py <arm|baselines> <seed> <out.json>"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, torch
from common import G, train, evolve, activation
W_ = 12; H = 20
G.TASKS.update({"lorenz": (12, 32, 1, "reg"), "narma10": (24, 32, 1, "reg"), "mg_q": (90, 32, 1, "reg"), "lorenz_q": (90, 32, 1, "reg"), "narma10_q": (324, 32, 1, "reg")}); TASKS = G.TASKS
ARMS = ["entangled3", "entangled2", "prodtanh3", "sumcos3", "classical", "single", "ptanh", "tanh", "qmlp"]


def gen_series(task, rng, n, par=None):
    """Raw series of n samples and, for NARMA10, the input; par changes the dynamics (Lorenz rho, Mackey-Glass tau)."""
    if task == "lorenz":
        rho = 28. if par is None else par
        def f(v): x, y, z = v; return np.array([10 * (y - x), x * (rho - z) - y, x * y - 8 / 3 * z])
        v = np.array([1., 1., 1.]) + rng.normal(0, 1, 3); out = []
        for t in range(1000 + 5 * n):
            k1 = f(v); k2 = f(v + .005 * k1); k3 = f(v + .005 * k2); k4 = f(v + .01 * k3); v = v + .01 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if t >= 1000 and (t - 1000) % 5 == 0: out.append(v[0])
        return np.array(out), None
    if task == "mg":
        tau = 17 if par is None else int(par); N = n + tau + 1 + 100; x = np.zeros(N); x[:tau + 1] = 1.2 + .1 * rng.uniform(-1, 1, tau + 1)
        for t in range(tau, N - 1): x[t + 1] = x[t] + .2 * x[t - tau] / (1 + x[t - tau] ** 10) - .1 * x[t]
        return x[tau + 1 + 100:], None
    N = n + 200; u = rng.uniform(0, .5, N); y = np.zeros(N)
    for t in range(9, N - 1): y[t + 1] = .3 * y[t] + .05 * y[t] * y[t - 9:t + 1].sum() + 1.5 * u[t - 9] * u[t] + .1
    return y[200:], u[200:]


def windows(s, u):
    n = len(s) - W_; X = np.stack([s[i:i + W_] if u is None else np.concatenate([s[i:i + W_], u[i:i + W_]]) for i in range(n)]); return X, s[W_:]


def quad(X):
    d = X.shape[1]; i, j = np.triu_indices(d); return np.concatenate([X, X[:, i] * X[:, j]], 1)


def build(task, seed):
    """Training trajectory with partitions, and the two families of test trajectories (all scaled with training limits)."""
    k = {"mg": 0, "lorenz": 1, "narma10": 2}[task]; rng = np.random.default_rng(5000 + 10 * seed + k)
    s, u = gen_series(task, rng, 1500); n = len(s) - W_; tr, va, te = np.split(np.arange(n), [int(.6 * n), int(.8 * n)])
    lim = lambda a: (a[:tr[-1] + W_ + 1].min(), a[:tr[-1] + W_ + 1].max()); ls = lim(s); lu = lim(u) if u is not None else None
    sc = lambda a, l: (a - l[0]) / (l[1] - l[0])
    ss, uu = sc(s, ls), (sc(u, lu) if u is not None else None); X, y = windows(ss, uu)
    sets = {}
    for fam, pars in (("indep", [None] * 10), ("shift", {"lorenz": [25., 31.] * 5, "mg": [16, 18] * 5}.get(task, []))):
        if not pars: continue
        Xs, ys = [], []
        for j, p in enumerate(pars):
            r = np.random.default_rng(900000 + 1000 * seed + 100 * k + 10 * (fam == "shift") + j); a, b = gen_series(task, r, 312, p)
            Xj, yj = windows(sc(a, ls), sc(b, lu) if b is not None else None); Xs.append(Xj); ys.append(yj)
        sets[fam] = (np.concatenate(Xs), np.concatenate(ys))
    return dict(s=ss, u=uu, X=X, y=y, idx=(tr, va, te), sets=sets)


def multistep(pred, s, u, te):
    st = te[te + W_ + H - 1 < len(s)]; win = np.stack([s[i:i + W_] for i in st]); err = []
    for h in range(H):
        X = win if u is None else np.concatenate([win, np.stack([u[i + h:i + h + W_] for i in st])], 1)
        p = pred(X); err.append(float(np.sqrt(np.mean((p - s[st + W_ + h]) ** 2)))); win = np.concatenate([win[:, 1:], p[:, None]], 1)
    return err


def metrics(pred, B, with_multi=True):
    X, y = B["X"][B["idx"][2]], B["y"][B["idx"][2]]; e = pred(X) - y
    r = dict(mse=float(np.mean(e ** 2)), mae=float(np.abs(e).mean()), nrmse=float(np.sqrt(np.mean(e ** 2)) / y.std()))
    for fam, (Xs, ys) in B["sets"].items(): r[fam + "_mse"] = float(np.mean((pred(Xs) - ys) ** 2))
    if with_multi: r["multistep"] = multistep(pred, B["s"], B["u"], B["idx"][2])
    return r


def split(B): return [(B["X"][i], B["y"][i]) for i in B["idx"]]


def nvar_feats(Z, k, two):
    d = Z.shape[1] // 2 if two else Z.shape[1]; cols = list(range(d - k, d)) + (list(range(2 * d - k, 2 * d)) if two else []); L = Z[:, cols]
    i, j = np.triu_indices(L.shape[1]); return np.c_[np.ones(len(L)), L, L[:, i] * L[:, j]]


def ridge(A, y, lam): return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)


def baselines(task, seed):
    B = build(task, seed); (Xa, ya), (Xv, yv), _ = split(B); two = B["u"] is not None; out = {}
    A = np.c_[Xa, np.ones(len(Xa))]; w = np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ ya)
    for nm, f in (("persistence", lambda Z: Z[:, W_ - 1]), ("linear_ar", lambda Z: np.c_[Z, np.ones(len(Z))] @ w)):
        t0 = time.time(); out[nm] = dict(metrics(f, B), time_s=time.time() - t0, configs=1)
    t0 = time.time(); best = (1e9, None)                                           # NVAR: 5 delays x 14 ridge values = 70 configurations
    for k in (2, 4, 6, 8, 12):
        Fa, Fv = nvar_feats(Xa, k, two), nvar_feats(Xv, k, two)
        for lam in 10. ** np.linspace(-9, 4, 14):
            wv = ridge(Fa, ya, lam); m = np.mean((Fv @ wv - yv) ** 2)
            if m < best[0]: best = (m, (k, lam, wv))
    k, lam, wv = best[1]; out["nvar"] = dict(metrics(lambda Z: nvar_feats(Z, k, two) @ wv, B), time_s=time.time() - t0, configs=70, params=len(wv))
    t0 = time.time(); rng = np.random.default_rng(31000 + seed); d = Xa.shape[1]; N = 200; best = (1e9, None)
    Win0 = rng.uniform(-1, 1, (N, d)); mask = rng.random((N, N)) < .1; R0 = rng.uniform(-1, 1, (N, N)) * mask; R0 /= max(abs(np.linalg.eigvals(R0)))
    def states(Z, rho, a, sc):
        x = np.zeros((len(Z), N)); lag = Z.shape[1] // (2 if two else 1)
        for t in range(W_):
            inp = np.c_[Z[:, t:t + 1], Z[:, lag + t:lag + t + 1]] if two else Z[:, t:t + 1]; Wi = Win0[:, [0, d // 2]] if two else Win0[:, :1]
            x = (1 - a) * x + a * np.tanh(sc * inp @ Wi.T + rho * x @ R0.T)
        return np.c_[x, Z, np.ones(len(Z))]
    for _ in range(72):
        rho, a, sc, lam = rng.uniform(.3, 1.3), rng.uniform(.2, 1), rng.uniform(.1, 2), 10 ** rng.uniform(-8, -1)
        wv = ridge(states(Xa, rho, a, sc), ya, lam); m = np.mean((states(Xv, rho, a, sc) @ wv - yv) ** 2)
        if m < best[0]: best = (m, (rho, a, sc, wv))
    rho, a, sc, wv = best[1]; out["esn"] = dict(metrics(lambda Z: states(Z, rho, a, sc) @ wv, B), time_s=time.time() - t0, configs=72, params=len(wv))
    return out


def run(arm, seed):
    rows = []
    for task in ("mg", "lorenz", "narma10"):
        B = build(task, seed); q = arm == "qmlp"; act = "ptanh" if q else arm; tk = task + "_q" if q else task; dims = TASKS[tk]
        feat = (lambda Z: quad(Z)) if q else (lambda Z: Z)
        P = [(torch.tensor(feat(x), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)) for x, y in split(B)]
        t0 = time.time(); b = evolve(act, dims, P, seed, tk); W = []
        gen = torch.Generator().manual_seed(777000 + 10 * seed + list(TASKS).index(tk))
        val, test = train(act, dims, P, [b[0]], [b[1]], [b[2:]], 200, gen, keep=True, capture=W); el = time.time() - t0
        ph, be, m = (torch.tensor(v, dtype=torch.float32) for v in ([b[0]], [b[1]], b[2:]))
        net = lambda Z: ((activation(act, (torch.tensor(feat(Z), dtype=torch.float32) @ W[0] + W[1])[None], ph, be)[0] * m) @ W[2] + W[3])[:, 0].detach().numpy()
        rows.append(dict(arm=arm, seed=seed, task=task, phi=b[0], beta=b[1], sparsity=1 - sum(b[2:]) / dims[1], time_s=el, configs=72, epochs=200,
                         params=int(sum(w.numel() for w in W)), **metrics(net, B)))
    return rows


if __name__ == "__main__":
    a, sd = sys.argv[1], int(sys.argv[2])
    json.dump({t: baselines(t, sd) for t in ("mg", "lorenz", "narma10")} if a == "baselines" else run(a, sd), open(sys.argv[3], "w"))
