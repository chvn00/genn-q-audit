"""Active parameters when units are combined inside blocks. The mask multiplies the OUTPUT of a unit, after the activation. In a
block that accumulates (product in entangled2/3 and prodtanh3, mean in sumcos3) the pre-activation of a masked unit still enters
every later unit of its block, so its incoming weights and bias stay active whenever a later unit of the block is unmasked.
    feeding units  = units with an unmasked unit at the same or a later position of their block (elementwise: unmasked units)
    active params  = (inputs+1)*feeding + outputs*unmasked + outputs        (the two genes are not counted, as in the nominal count)
The masks of the forecasting comparison were not stored, so the deterministic search (same seeds) is run again for the four block
arms and the recovered fraction of masked units is checked against the stored one. The masks of the earlier experiments are stored.
Writes data/rev_fc2_masks.csv, data/rev_fc2_budget.csv and data/rev_active_timing.csv."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pathlib import Path
from multiprocessing import Pool
R = Path(__file__).resolve().parents[2]
BLOCK = {"entangled2": 2, "entangled3": 3, "prodtanh3": 3, "sumcos3": 3}
SEEDS = [42] + list(range(1, 30))


def feeding(mask, G):
    m = np.asarray(mask, bool)
    return sum(int(np.logical_or.accumulate(m[s:s + G][::-1]).sum()) for s in range(0, len(m), G))


def one(job):
    arm, seed, task = job
    torch.set_num_threads(1)
    from forecast2 import build, split, evolve, TASKS
    B = build(task, seed)
    P = [(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)) for x, y in split(B)]
    b = evolve(arm, TASKS[task], P, seed, task)
    return dict(arm=arm, seed=seed, task=task, mask="".join(str(int(v)) for v in b[2:]), phi=b[0], beta=b[1])


if __name__ == "__main__":
    raw = pd.read_csv(R / "data" / "rev_fc2_raw.csv")
    f = R / "data" / "rev_fc2_masks.csv"
    if not f.exists():
        jobs = [(a, s, t) for a in BLOCK for s in SEEDS for t in ("mg", "lorenz", "narma10")]
        with Pool(int(os.environ.get("WORKERS", 2))) as p: rec = p.map(one, jobs, chunksize=1)
        pd.DataFrame(rec).to_csv(f, index=False)
    masks = pd.read_csv(f, dtype={"mask": str}).set_index(["arm", "seed", "task"])
    IN = {"mg": 12, "lorenz": 12, "narma10": 24}; INQ = {"mg": 90, "lorenz": 90, "narma10": 324}; H = 32
    nets = ["entangled3", "entangled2", "prodtanh3", "sumcos3", "classical", "single", "ptanh", "tanh", "qmlp"]
    rows, mism = [], 0
    for r in raw[raw.arm.isin(nets + ["nvar", "esn"])].itertuples():
        row = dict(arm=r.arm, seed=r.seed, task=r.task, time_s=r.time_s, configs=r.configs, nominal=r.params)
        if r.arm in ("nvar", "esn"):
            row.update(unmasked=np.nan, feeding=np.nan, active=r.params)
        else:
            a = int(round(H * (1 - r.sparsity))); fd = a
            if r.arm in BLOCK:
                k = masks.loc[(r.arm, r.seed, r.task)]; m = [int(c) for c in k["mask"]]
                mism += int(sum(m) != a or abs(k.phi - r.phi) > 1e-9 or abs(k.beta - r.beta) > 1e-9)
                fd = feeding(m, BLOCK[r.arm])
            i = INQ[r.task] if r.arm == "qmlp" else IN[r.task]
            row.update(unmasked=a, feeding=fd, active=(i + 1) * fd + a + 1)
        rows.append(row)
    print("block runs whose recovered mask/genes differ from the stored ones:", mism)
    d = pd.DataFrame(rows)
    g = d.groupby(["task", "arm"]).agg(n=("seed", "count"), nominal_params=("nominal", "mean"), active_units=("unmasked", "mean"), feeding_units=("feeding", "mean"), active_params=("active", "mean"), configs=("configs", "mean"), time_s=("time_s", "mean")).round(2)
    g.to_csv(R / "data" / "rev_fc2_budget.csv"); print(g.to_string())
    from common import TASKS, ext
    t = []
    for task, (din, h, o, kind) in TASKS.items():
        for act, G in (("entangled2", 2), ("entangled3", 3)):
            ms = [ext(act, s)[task, "evolved"]["mask"] for s in SEEDS]
            a = np.mean([sum(m) for m in ms]); fd = np.mean([feeding(m, G) for m in ms])
            t.append(dict(task=task, activation=act, total=din * h + h + h * o + o, unmasked=a, feeding=fd,
                          active_old=din * a + a + a * o + o, active=(din + 1) * fd + a * o + o))
    t = pd.DataFrame(t).round(2); t.to_csv(R / "data" / "rev_active_timing.csv", index=False); print(t.to_string())
