"""Runs every corrected experiment: 30 seeds x (GENN-Q, VQC, encoding scale, extended GENN-Q). Finished files are skipped."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parents[1] / "data" / "seed_results"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42] + list(range(1, 30))
ACTS = ["classical", "single", "entangled2", "entangled3", "relu", "tanh", "gelu"]
jobs = [("vqc", ["vqc_corrected.py", str(s)], OUT / f"vqc_{s}.json") for s in SEEDS] + \
       [(a, ["gennq_corrected.py", a, str(s)], OUT / f"gennq_{a}_{s}.json") for s in SEEDS for a in ACTS] + \
       [("scale", ["vqc_scale.py", str(s)], OUT / f"scale_{s}.json") for s in SEEDS] + \
       [(a, ["gennq_extended.py", a, str(s)], OUT / f"ext_{a}_{s}.json") for s in SEEDS for a in ACTS + ["sine", "ptanh", "pgelu"]]
# explainability needs the ext_* files
xai = [("xv", ["xai_vqc.py", str(s)], OUT / f"xai_vqc_{s}.json") for s in SEEDS] + [("xg", ["xai_gennq.py", str(s)], OUT / f"xai_gennq_{s}.json") for s in SEEDS]
def go(j):
    if j[2].exists(): return 0
    tmp = str(j[2]) + ".tmp"
    r = subprocess.run([sys.executable, *j[1], tmp], cwd=HERE, capture_output=True, text=True)
    if r.returncode: print("FAILED", j[1], r.stderr[-800:], flush=True); return 1
    os.replace(tmp, j[2]); return 0
t = time.time()
with ThreadPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as ex:
    bad = 0
    for part in (jobs, xai):
        for n, r in enumerate(ex.map(go, part), 1):
            bad += r
            if n % 15 == 0: print(f"{n}/{len(part)} {time.time() - t:.0f}s", flush=True)
print("failed:", bad)
