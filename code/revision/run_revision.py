"""Runs every revision experiment (30 seeds); finished files are skipped. Timing runs last, alone.
Usage: WORKERS=2 python run_revision.py [part ...]   parts: vqc reparam cartpole forecast forecast2 ablation timing"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parents[1] / "data" / "revision"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42] + list(range(1, 30)); A5 = ["classical", "single", "entangled3", "tanh", "ptanh"]
J = {"vqc": [(["vqc_factorial.py", str(s)], OUT / f"factorial_{s}.json") for s in SEEDS],
     "reparam": [(["reparam.py", str(s)], OUT / f"reparam_{s}.json") for s in SEEDS],
     "cartpole": [(["cartpole.py", str(s)], OUT / f"cartpole_{s}.json") for s in SEEDS],
     "forecast": [(["forecast.py", "baselines", "0"], OUT / "forecast_baselines.json")] + [(["forecast.py", a, str(s)], OUT / f"forecast_{a}_{s}.json") for s in SEEDS for a in A5],
     "forecast2": [(["forecast2.py", a, str(s)], OUT / f"fc2_{a}_{s}.json") for s in SEEDS for a in ["baselines", "entangled3", "entangled2", "prodtanh3", "sumcos3", "classical", "single", "ptanh", "tanh", "qmlp"]],
     "ablation": [(["ablation.py", a, str(s)], OUT / f"ablation_{a}_{s}.json") for s in SEEDS for a in A5],
     "timing": [(["timing.py"], OUT / "timing.json")]}
def go(j):
    if j[1].exists(): return 0
    tmp = str(j[1]) + ".tmp"; r = subprocess.run([sys.executable, "-B", *j[0], tmp], cwd=HERE, capture_output=True, text=True)
    if r.returncode: print("FAILED", j[0], r.stderr[-1500:], flush=True); return 1
    os.replace(tmp, j[1]); return 0
t, bad = time.time(), 0
for part in (sys.argv[1:] or list(J)):
    with ThreadPoolExecutor(1 if part == "timing" else int(os.environ.get("WORKERS", 2))) as ex:
        for n, r in enumerate(ex.map(go, J[part]), 1):
            bad += r
            if n % 10 == 0 or n == len(J[part]): print(f"{part} {n}/{len(J[part])} {time.time() - t:.0f}s", flush=True)
print("failed:", bad)
