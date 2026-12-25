"""Shared helpers of the revision experiments. They import the corrected code unchanged."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); COR = os.path.join(HERE, "..", "corrected")
sys.path.insert(0, COR)
import numpy as np, torch
from activations import activation
import gennq_corrected as G
from gennq_corrected import TASKS, data, train, evolve
RES = os.path.join(HERE, "..", "..", "data", "seed_results"); REV = os.path.join(HERE, "..", "..", "data", "revision"); os.makedirs(REV, exist_ok=True)
SEEDS = [42] + list(range(1, 30))


def ext(act, seed):
    return {(r["task"], r["arm"]): r for r in json.load(open(f"{RES}/ext_{act}_{seed}.json"))}


def dfun(act):
    """f and f' as functions of the pre-activation, for saturation statistics (genes of 'p*' controls applied outside)."""
    return {"tanh": (torch.tanh, lambda z: 1 - torch.tanh(z) ** 2), "gelu": (torch.nn.functional.gelu, None), "sin": (torch.sin, torch.cos)}[act]


def train_rec(act, dims, parts, phi, beta, mask, epochs, gen, w1s=1.0, b1s=1.0, b1add=0.0, lr1=1e-3, rec=True, capture=None, eps=1e-8, eps1=None):
    """Same as gennq_corrected.train for one network (identical random draws), plus
    (i) optional rescaling of the first layer at initialisation (W1 <- w1s W1, b1 <- b1s b1 + b1add),
    (ii) its own learning rate lr1 for W1 and b1, and (iii) per-epoch diagnostics."""
    (d, h, o, kind) = dims; K = 1
    ph, be, mk = (torch.tensor(np.array(v), dtype=torch.float32) for v in ([phi], [beta], [mask]))
    P = [torch.empty(s).uniform_(-b, b, generator=gen) for s, b in (((K, d, h), d ** -.5), ((K, 1, h), d ** -.5), ((K, h, o), h ** -.5), ((K, 1, o), h ** -.5))]
    with torch.no_grad():
        P[0] *= w1s; P[1] *= b1s; P[1] += b1add
    for p in P: p.requires_grad_()
    opt = torch.optim.Adam([{"params": P[:2], "lr": lr1, "eps": eps if eps1 is None else eps1}, {"params": P[2:], "lr": 1e-3}], eps=eps)
    A = {"fsin": "sine"}.get(act, act)
    def pre(X): return torch.baddbmm(P[1], X, P[0])
    def act_out(z):
        if act == "fsin": return torch.sin(z)
        return activation(A, z, ph, be)
    def net(X): return torch.baddbmm(P[3], act_out(pre(X)) * mk.unsqueeze(1), P[2])
    def score(part):
        X, y = part
        with torch.no_grad():
            out = net(X.expand(K, -1, -1))
            return float(((out.argmax(-1) == y).float().mean(1) if kind == "clf" else -((out[..., 0] - y) ** 2).mean(1))[0])
    (X, y), n = parts[0], len(parts[0][0]); diag = parts[0][0][:512]
    val, test, gW, sat, spread, eff = [], [], [], [], [], []
    for _ in range(epochs):
        perm = torch.rand(K, n, generator=gen).argsort(1); g2 = []
        for s in range(0, n, 64):
            idx = perm[:, s:s + 64]; out = net(X[idx]); yb = y[idx]
            loss = (torch.nn.functional.cross_entropy(out.reshape(-1, o), yb.reshape(-1)) if kind == "clf" else ((out[..., 0] - yb) ** 2).mean()) * K
            opt.zero_grad(); loss.backward()
            if rec: g2.append(float(P[0].grad.norm()))
            opt.step()
        val.append(score(parts[1])); test.append(score(parts[2]))
        if capture is not None and (len(val) == 1 or val[-1] > max(val[:-1])): capture[:] = [p.detach()[0].clone() for p in P]
        if rec:
            gW.append(float(np.mean(g2)))
            with torch.no_grad():
                z = pre(diag[None]); zr = z.requires_grad_()
            with torch.enable_grad():
                a = act_out(zr); gr = torch.autograd.grad(a.sum(), zr)[0]
            m = mk.view(-1).bool()
            sat.append(float((gr.abs()[..., m] < .1).float().mean())); spread.append(float(z[..., m].std()))
            # effective gain: mean |d a / d z| times the norm of W1 (rate at which the input moves the unit)
            eff.append(float(gr.abs()[..., m].mean() * P[0].detach()[0][:, m].norm(dim=0).mean()))
    return dict(val=val, test=test, gradW1=gW, saturation=sat, pre_std=spread, gain=eff)
