"""
Driver for the multi-seed replication sweep. Launches one isolated subprocess
per (tag, seed) via seed_sweep_worker.py, bounded to N_WORKERS concurrent
processes, and writes results into RESULTS_DIR/<tag>_<seed>.json.

Seeds: [42] + 1..29 -- 30 seeds total, including the original anchor seed
already reported in the manuscript as one legitimate member of the sample
(not double-counted, not cherry-picked out).
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GNNQ_DIR = "/Users/cesarvalencia/Desktop/GNNq"
RESULTS_DIR = Path("/tmp/seed_sweep_results")
RESULTS_DIR.mkdir(exist_ok=True)

VARIANTS = [
    ("classical", "gennq_benchmarks_mac"),
    ("single_qubit", "gennq_true_quantum"),
    ("multiqubit_g2", "gennq_multiqubit"),
]
SEEDS = [42] + list(range(1, 30))
N_WORKERS = 10


def run_job(tag, modname, seed):
    outfile = RESULTS_DIR / f"{tag}_{seed}.json"
    if outfile.exists():
        return (tag, seed, "skipped-exists")
    logfile = RESULTS_DIR / f"{tag}_{seed}.log"
    t0 = time.time()
    with open(logfile, "w") as lf:
        proc = subprocess.run(
            [sys.executable, "seed_sweep_worker.py", tag, modname, str(seed), str(outfile)],
            cwd=GNNQ_DIR, stdout=lf, stderr=subprocess.STDOUT,
            env={"PYTHONPATH": GNNQ_DIR, "PATH": "/usr/bin:/bin:/usr/local/bin"},
        )
    status = "ok" if proc.returncode == 0 and outfile.exists() else f"FAILED(rc={proc.returncode})"
    return (tag, seed, status, time.time() - t0)


def main():
    jobs = [(tag, modname, seed) for (tag, modname) in VARIANTS for seed in SEEDS]
    print(f"Total jobs: {len(jobs)}; workers: {N_WORKERS}")
    t0 = time.time()
    done, failed = 0, []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_job, tag, modname, seed): (tag, seed) for (tag, modname, seed) in jobs}
        for fut in as_completed(futs):
            result = fut.result()
            done += 1
            if result[2] not in ("ok", "skipped-exists"):
                failed.append(result)
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] elapsed={time.time()-t0:.0f}s last={result}")
    print("TOTAL elapsed:", time.time() - t0)
    print("Failed jobs:", failed)


if __name__ == "__main__":
    main()
