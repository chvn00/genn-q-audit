"""
Driver for the standard-activation baseline sweep (ReLU / tanh / GELU).
Launches one isolated subprocess per (activation, seed) via
seed_sweep_worker_stdact.py, bounded to N_WORKERS concurrent processes,
mirroring seed_sweep_driver.py's structure and using the identical seed set
(42, plus 1..29) so results merge directly with seed_sweep_results.csv.
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GNNQ_DIR = "/Users/cesarvalencia/Desktop/GNNq"
RESULTS_DIR = Path("/tmp/seed_sweep_results_stdact")
RESULTS_DIR.mkdir(exist_ok=True)

ACTIVATIONS = ["relu", "tanh", "gelu"]
SEEDS = [42] + list(range(1, 30))
N_WORKERS = 10


def run_job(activation, seed):
    outfile = RESULTS_DIR / f"{activation}_{seed}.json"
    if outfile.exists():
        return (activation, seed, "skipped-exists")
    logfile = RESULTS_DIR / f"{activation}_{seed}.log"
    t0 = time.time()
    with open(logfile, "w") as lf:
        proc = subprocess.run(
            [sys.executable, "seed_sweep_worker_stdact.py", activation, str(seed), str(outfile)],
            cwd=GNNQ_DIR, stdout=lf, stderr=subprocess.STDOUT,
            env={"PYTHONPATH": GNNQ_DIR, "PATH": "/usr/bin:/bin:/usr/local/bin"},
        )
    status = "ok" if proc.returncode == 0 and outfile.exists() else f"FAILED(rc={proc.returncode})"
    return (activation, seed, status, time.time() - t0)


def main():
    jobs = [(activation, seed) for activation in ACTIVATIONS for seed in SEEDS]
    print(f"Total jobs: {len(jobs)}; workers: {N_WORKERS}")
    t0 = time.time()
    done, failed = 0, []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_job, activation, seed): (activation, seed) for (activation, seed) in jobs}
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
