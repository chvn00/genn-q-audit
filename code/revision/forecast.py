"""Adjustment 6. Forecasting beyond Mackey-Glass: Lorenz (x component) and NARMA10, with the GENN-Q search and
final training of gennq_corrected (hidden layer of 32, 200 epochs), sequential 60/20/20 partitions and scaling with
training limits. One-step metrics (MSE, RMSE, MAE, NRMSE) at the best-validation epoch, and iterated multi-step
forecasts of 1..20 steps from every test position (NARMA10 receives the true future input u).
Usage: python forecast.py <activation> <seed> <out.json>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, torch
from common import G, data, train, evolve, activation
G.TASKS.update({"lorenz": (12, 32, 1, "reg"), "narma10": (24, 32, 1, "reg")}); TASKS = G.TASKS; H = 20


def series(task):
    """Returns the scaled target series s and, for NARMA10, the scaled input u; n examples and split indices."""
    if task == "lorenz":
        def f(v): x, y, z = v; return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])
        v, out = np.array([1., 1., 1.]), []
        for t in range(1000 + 5 * 1500):
            k1 = f(v); k2 = f(v + .005 * k1); k3 = f(v + .005 * k2); k4 = f(v + .01 * k3); v = v + .01 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if t >= 1000 and (t - 1000) % 5 == 0: out.append(v[0])
        s, u = np.array(out), None
    elif task == "narma10":
        rng = np.random.default_rng(2026); N = 1500 + 200; u = rng.uniform(0, .5, N); y = np.zeros(N)
        for t in range(9, N - 1): y[t + 1] = .3 * y[t] + .05 * y[t] * y[t - 9:t + 1].sum() + 1.5 * u[t - 9] * u[t] + .1
        s, u = y[200:], u[200:]
    n = len(s) - 12; tr, va, te = np.split(np.arange(n), [int(.6 * n), int(.8 * n)])
    lim = lambda a: (a[:tr[-1] + 13].min(), a[:tr[-1] + 13].max()); lo, hi = lim(s); s = (s - lo) / (hi - lo)
    if u is not None: lo, hi = lim(u); u = (u - lo) / (hi - lo)
    return s, u, n, (tr, va, te)


def parts_of(task):
    if task == "mg":
        P = data("mg", 0); x = np.zeros(1518); x[:18] = 1.2
        for t in range(17, 1517): x[t + 1] = x[t] + .2 * x[t - 17] / (1 + x[t - 17] ** 10) - .1 * x[t]
        s = x[18:]; n = len(s) - 12; idx = np.split(np.arange(n), [int(.6 * n), int(.8 * n)]); lo, hi = s[:idx[0][-1] + 13].min(), s[:idx[0][-1] + 13].max()
        return P, (s - lo) / (hi - lo), None, idx
    s, u, n, idx = series(task)
    X = np.stack([s[i:i + 12] if u is None else np.concatenate([s[i:i + 12], u[i:i + 12]]) for i in range(n)]); y = s[12:]
    return [(torch.tensor(X[i], dtype=torch.float32), torch.tensor(y[i], dtype=torch.float32)) for i in idx], s, u, idx


def multistep(pred, s, u, te):
    """Iterated forecasts: pred maps (N, d) windows to (N,) next values. Returns RMSE per horizon 1..H."""
    st = te[te + 12 + H - 1 < len(s)]; win = np.stack([s[i:i + 12] for i in st]); err = []
    for h in range(H):
        X = win if u is None else np.concatenate([win, np.stack([u[i + h:i + h + 12] for i in st])], 1)
        p = pred(X); err.append(float(np.sqrt(np.mean((p - s[st + 12 + h]) ** 2)))); win = np.concatenate([win[:, 1:], p[:, None]], 1)
    return err


def baselines(task):
    P, s, u, (tr, va, te) = parts_of(task); X, y = P[0][0].numpy().astype(float), P[0][1].numpy().astype(float)
    A = np.c_[X, np.ones(len(X))]; w = np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ y)
    ar = lambda Z: np.c_[Z, np.ones(len(Z))] @ w; per = lambda Z: Z[:, 11]; Xt, yt = P[2][0].numpy(), P[2][1].numpy(); sdv = yt.std(); out = {}
    for nm, f in (("persistence", per), ("linear_ar", ar)):
        e = f(Xt) - yt; out[nm] = dict(mse=float(np.mean(e ** 2)), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.abs(e).mean()), nrmse=float(np.sqrt(np.mean(e ** 2)) / sdv), multistep=multistep(f, s, u, te))
    return out


def run(act, seed):
    rows = []
    for task in ("mg", "lorenz", "narma10"):
        k = list(TASKS).index(task); dims = TASKS[task]; P, s, u, idx = parts_of(task)
        b = evolve(act, dims, P, seed, task); W = []
        gen = torch.Generator().manual_seed(777000 + 10 * seed + k)
        val, test = train(act, dims, P, [b[0]], [b[1]], [b[2:]], 200, gen, keep=True, capture=W)
        ph, be, m = torch.tensor([b[0]], dtype=torch.float32), torch.tensor([b[1]], dtype=torch.float32), torch.tensor(b[2:], dtype=torch.float32)
        net = lambda Z: ((activation(act, (torch.tensor(Z, dtype=torch.float32) @ W[0] + W[1])[None], ph, be)[0] * m) @ W[2] + W[3])[:, 0].detach().numpy()
        Xt, yt = P[2][0].numpy(), P[2][1].numpy(); e = net(Xt) - yt
        r = dict(activation=act, seed=seed, task=task, phi=b[0], beta=b[1], sparsity=1 - sum(b[2:]) / dims[1],
                 mse=float(np.mean(e ** 2)), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.abs(e).mean()), nrmse=float(np.sqrt(np.mean(e ** 2)) / yt.std()), multistep=multistep(net, s, u, idx[2]))
        for B in (20, 60, 200): i = int(np.argmax(val[:B])); r[f"test{B}"] = -test[i]
        rows.append(r)
    return rows


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "baselines": json.dump({t: baselines(t) for t in ("mg", "lorenz", "narma10")}, open(sys.argv[3], "w"))
    else: json.dump(run(a, int(sys.argv[2])), open(sys.argv[3], "w"))
