"""Fill the reference cache (TKB_REF_CACHE) for every workload and input set of the given tasks, with
NumPy only: no JAX, no TPU. Run it on a pod while the TPU keepalive runs, so the slow float64 oracles do
not leave the TPU idle; the harness and calibrate_errors.py then read the cache (same seeds).

usage: TKB_REF_CACHE=<dir> [TKB_SEED=<seed>] python validation/precompute_references.py <task_dir> [<task_dir> ...]
(TKB_SEED: the harness --seed, e.g. the secret seed of a scoring out_dir; default 0)
"""
import os
import sys
import time

from tkb import harness


def main():
    if not os.environ.get("TKB_REF_CACHE"):
        sys.exit("set TKB_REF_CACHE")
    seed = int(os.environ.get("TKB_SEED", "0"))
    for task_dir in sys.argv[1:]:
        task = harness.load_task(task_dir)
        reference = harness.load_impl(task["dir"] / "reference.py").run
        for w, workload in enumerate(task["workloads"]):
            t0 = time.time()
            for s in range(harness.INPUT_SETS):  # seeds match harness --seed (and calibrate_errors.py at 0)
                harness.inputs_and_references(task, workload["axes"], [seed, w, s], reference)
            print(f"{task['name']} {workload['id']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
