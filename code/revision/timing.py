"""Adjustment 7. Computational cost and scalability. Single process, one thread, 10 repetitions (median and IQR).
  closed_form : closed form of the circuit activations vs state-vector simulation of the same blocks,
                widths 16..256 and block sizes 1..8 (also the largest difference between both)
  networks    : training time per epoch, inference latency (one sample) and throughput (4096 samples) per activation
                and task, total and active parameters (masks of the evolved networks of the 30 seeds)
Usage: python timing.py <out.json>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, platform, subprocess, numpy as np, torch
from common import TASKS, data, train, ext, activation, SEEDS
from active_params import feeding
torch.set_num_threads(1); REP = 10


def med(f, rep=REP):
    t = []
    for _ in range(rep): t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return dict(median=float(np.median(t)), q1=float(np.percentile(t, 25)), q3=float(np.percentile(t, 75)))


def statevector(theta, G):
    """theta: (B, H). Exact simulation: RY on each qubit, CNOT chain, <Z_i>, block by block."""
    B, H = theta.shape; out = np.empty((B, H))
    for s in range(0, H, G):
        t = theta[:, s:s + G]; g = t.shape[1]; c, si = np.cos(t / 2), np.sin(t / 2); psi = np.ones((B, 1))
        for q in range(g): psi = np.einsum("bi,bj->bij", psi, np.stack([c[:, q], si[:, q]], 1)).reshape(B, -1)
        idx = np.arange(2 ** g); bits = (idx[:, None] >> (g - 1 - np.arange(g))) & 1
        for q in range(g - 1):  # CNOT(q, q+1): flip target bit where control is 1
            tgt = idx ^ (bits[:, q] << (g - 2 - q)); psi = psi[:, tgt]; bits = (idx[:, None] >> (g - 1 - np.arange(g))) & 1
        p = psi ** 2; z = 1 - 2 * bits; out[:, s:s + g] = p @ z
    return out


def run():
    hw = dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__, cpu=subprocess.run("lscpu | grep 'Model name' | cut -d: -f2", shell=True, capture_output=True, text=True).stdout.strip(),
              cores=os.cpu_count(), threads_used=1, memory_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1))
    cf = []; rng = np.random.default_rng(0)
    for H in (16, 32, 64, 128, 256):
        for Gs in (1, 2, 3, 4, 8):
            x = rng.uniform(-2, 2, (256, H)); th = 2 * .3 + 1.7 * x
            name = "single" if Gs == 1 else "entangled_any"
            def closed(): c = np.cos(th); return np.concatenate([np.cumprod(c[:, s:s + Gs], 1) for s in range(0, H, Gs)], 1)
            diff = float(np.abs(closed() - statevector(th, Gs)).max())
            cf.append(dict(width=H, G=Gs, closed=med(closed), statevector=med(lambda: statevector(th, Gs), 3 if Gs == 8 and H >= 128 else REP), max_abs_diff=diff))
    nets = []
    for task, dims in TASKS.items():
        d, h, o, kind = dims; parts = data(task, 1); X1, Xb = parts[2][0][:1], parts[0][0][:4096] if len(parts[0][0]) >= 4096 else parts[0][0].repeat(int(np.ceil(4096 / len(parts[0][0]))), 1)[:4096]
        for act in ("classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu", "sine", "ptanh", "pgelu"):
            masks = [ext(act, s)[task, "evolved"]["mask"] for s in SEEDS]; a = float(np.mean([sum(m) for m in masks]))
            fd = float(np.mean([feeding(m, {"entangled2": 2, "entangled3": 3}.get(act, 1)) for m in masks]))
            gen = torch.Generator().manual_seed(1); tt = med(lambda: train(act, dims, parts, [.7], [1.], [[1] * h], 1, gen), 5)
            W = [torch.randn(d, h), torch.randn(1, h), torch.randn(h, o), torch.randn(1, o)]; ph, be, m = torch.tensor([.7]), torch.tensor([1.]), torch.ones(h)
            f = lambda Z: (activation(act, (Z @ W[0] + W[1])[None], ph, be)[0] * m) @ W[2] + W[3]
            with torch.no_grad():
                lat = med(lambda: f(X1), 200); thr = med(lambda: f(Xb), 20)
            nets.append(dict(task=task, activation=act, epoch_seconds=tt, latency_seconds=lat, batch4096_seconds=thr, throughput_per_s=4096 / thr["median"],
                             params_total=d * h + h + h * o + o, active_units_mean=a, params_active=float((d + 1) * fd + a * o + o)))
    return dict(hardware=hw, closed_form=cf, networks=nets)


if __name__ == "__main__":
    json.dump(run(), open(sys.argv[1], "w"))
