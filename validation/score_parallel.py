"""Run validation/score_agents_tpu.sh units in parallel, one worker per TPU chip, each process pinned to its chip.

Units are claimed with mkdir under <out>/.claims, which is atomic on the shared /work, so drivers on several hosts
of one slice can serve the same queue. Phase "setup" times each task's extra baselines and its A/A block; phase
"solutions" scores every runs/<task>/<agent>/solution.py and needs the setup of its task. The first driver writes the
secret seed and a manifest of every comparator file's sha256 (the frozen comparator set of this out_dir).

usage (repo root, on each host): PY=<venv python> python validation/score_parallel.py --runs R --out O --phase setup
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import secrets
import socket
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
# slice-wide settings a single-chip process must not see (it would wait for the other hosts)
SLICE_ENV = ["TPU_WORKER_ID", "TPU_WORKER_HOSTNAMES", "TPU_PROCESS_ADDRESSES", "TPU_TOPOLOGY", "TPU_TOPOLOGY_WRAP",
             "TPU_TOPOLOGY_ALT", "TPU_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE", "TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES",
             "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_CHIPS_PER_PROCESS_BOUNDS", "TPU_PROCESS_BOUNDS", "JOB_COMPLETION_INDEX",
             "MEGASCALE_COORDINATOR_ADDRESS", "MEGASCALE_NUM_SLICES", "MEGASCALE_SLICE_ID"]


def pinned_env(chip):
    env = {k: v for k, v in os.environ.items() if k not in SLICE_ENV}
    port = 8476 + chip
    env.update(TPU_VISIBLE_CHIPS=str(chip), TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1", TPU_PROCESS_BOUNDS="1,1,1",
               TPU_PROCESS_PORT=str(port), TPU_PROCESS_ADDRESSES=f"localhost:{port}", CLOUD_TPU_TASK_ID="0",
               TPU_SKIP_MDS_QUERY="true")
    return env


def task_dir(task):
    hits = sorted(REPO.glob(f"dataset/problems/L*/{task}")) + [REPO / "tasks" / task]
    return next(p for p in hits if (p / "task.json").exists())


def init_out(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    try:  # first driver wins; the seed stays secret to the scoring side
        fd = os.open(out / "seed", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, f"{secrets.randbelow(2**32)}\n".encode())
        os.close(fd)
    except FileExistsError:
        pass
    manifest = out / "comparators.json"
    if not manifest.exists():
        files = {}
        for t in sorted(p.name for p in runs.iterdir() if p.is_dir()):
            d = task_dir(t)
            files[t] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in sorted([d / "baseline.py", d / "shipped.py", *d.glob("*_xla.py")]) if f.exists()}
        tmp = manifest.with_name(f"comparators.{socket.gethostname()}.tmp")
        tmp.write_text(json.dumps(files, indent=1))
        os.replace(tmp, manifest)
    else:  # a later driver must score against the same files
        frozen = json.loads(manifest.read_text())
        for t, files in frozen.items():
            d = task_dir(t)
            for name, digest in files.items():
                if hashlib.sha256((d / name).read_bytes()).hexdigest() != digest:
                    raise SystemExit(f"comparator changed since this out_dir was started: {t}/{name}")


def units(runs, out, phase):
    tasks = sorted(p.name for p in runs.iterdir() if p.is_dir())
    if phase == "setup":
        return [(t, "-") for t in tasks if not (out / t / "aa-baseline" / "score.json").exists()]
    todo = []
    for t in tasks:
        if not (out / t / "aa-baseline" / "score.json").exists():
            raise SystemExit(f"run phase setup first: {t} has no A/A score")
        for sol in sorted((runs / t).glob("*/solution.py")):
            score = out / t / sol.parent.name / "score.json"
            if not score.exists() or '"refused": true' in score.read_text():
                todo.append((t, sol.parent.name))
    return todo


def worker(chip, queue, runs, out, py):
    done = []
    for task, agent in queue:
        try:
            os.makedirs(out / ".claims" / f"{task}__{agent}")
        except FileExistsError:
            continue  # another worker (this host or the other) has it
        r = subprocess.run(["bash", "validation/score_agents_tpu.sh", str(runs), str(out), task, agent],
                           cwd=REPO, env=pinned_env(chip) | {"PY": py})
        done.append((task, agent, r.returncode))
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--phase", required=True, choices=["setup", "solutions"])
    p.add_argument("--chips", default="0,1,2,3")
    a = p.parse_args()
    runs, out = a.runs.resolve(), a.out.resolve()
    init_out(runs, out)
    queue = units(runs, out, a.phase)
    chips = [int(c) for c in a.chips.split(",")]
    py = os.environ.get("PY", "python3")
    print(f"{socket.gethostname()}: {len(queue)} units on chips {chips}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(chips)) as pool:
        for done in pool.map(lambda c: worker(c, queue, runs, out, py), chips):
            for task, agent, rc in done:
                print(task, agent, rc, flush=True)


if __name__ == "__main__":
    main()
