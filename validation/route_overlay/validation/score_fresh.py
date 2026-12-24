"""Score frozen submissions with fresh, mirrored comparator runs. Launch once per host.

python validation/score_fresh.py --manifest selection.json --runs ARCHIVE --out PRIVATE --phase all
Each manifest row has id, task, agent, round and solution_sha256. Prepare PRIVATE/seed once.
Use plan or status without a TPU. all includes plain A/A and candidates, extra-aa is separate.
Keep PRIVATE private. Raw harness files contain the seed. Interrupted jobs leave .claims entries.
After confirming the old worker is gone, move its claim aside and rerun the same command.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tkb import score
from validation.scan_solution import findings
from validation.score_parallel import REPO, pinned_env, task_dir


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(rows, tasks, ids):
    seen, chosen = set(), []
    for r in rows:
        if any(not re.fullmatch(r"[\w-]+", r[k]) for k in ("task", "agent")):
            raise ValueError("Invalid task or agent")
        if type(r["id"]) is not int or type(r["round"]) is not int or r["round"] not in (1, 2, 3):
            raise ValueError("Expected integer id and round 1 to 3")
        key = f'r{r["round"]}/{r["task"]}/{r["agent"]}'
        if key in seen or r["id"] in seen or not re.fullmatch("[0-9a-f]{64}", r["solution_sha256"]):
            raise ValueError(f"Duplicate trial or invalid digest for {key}")
        seen.update((key, r["id"]))
        if (not tasks or r["task"] in tasks) and (not ids or r["id"] in ids):
            chosen.append((key, r))
    if not chosen or tasks - {r["task"] for _, r in chosen} or ids - {r["id"] for _, r in chosen}:
        raise ValueError("Unmatched selection filter")
    return chosen


def jobs(args):
    selected = select(json.loads(args.manifest.read_text()), set(args.tasks), set(map(int, args.ids)))
    queue = {"aa": [], "candidates": [], "extra-aa": []}
    paths = [Path(__file__), REPO / "validation/scan_solution.py", REPO / "validation/score_parallel.py",
             REPO / "tkb/harness.py", REPO / "tkb/score.py", REPO / "tkb/route_support.py"]
    evaluator = {p.name: digest(p) for p in paths}
    for task in sorted({r["task"] for _, r in selected}):
        directory = task_dir(task)
        files = {p.name: digest(p) for p in [directory / "task.json", *sorted(directory.glob("*.py"))]}
        extras = [p.stem for p in [directory / "shipped.py", *sorted(directory.glob("*_xla.py"))] if p.is_file()]
        common = dict(task=task, files=files, evaluator=evaluator)
        queue["aa"].append(dict(common, key=f"aa/{task}", labels=["baseline"]))
        for label in extras:
            if not args.labels or label in args.labels:
                queue["extra-aa"].append(dict(common, key=f"extra-aa/{task}/{label}", labels=[label]))
        for key, r in selected:
            if task == r["task"]:
                queue["candidates"].append(dict(common, key=key, labels=["baseline", *extras], id=r["id"],
                                                agent=r["agent"], round=r["round"], solution_sha256=r["solution_sha256"]))
    return queue


def schedule(labels, block):
    left = [*labels, "solution"]
    return [(name, 2 * block + 1) for name in left] + [(name, 2 * block + 2) for name in reversed(left)]


def check_process(run, workloads):
    if os.getenv("JAX_PLATFORMS") != "cpu" and not any("TPU" in d for d in run["devices"]):
        raise ValueError("Expected a TPU")
    if run["workloads"].keys() != workloads.keys():
        raise ValueError("Incomplete workload set")
    for name, entry in run["workloads"].items():
        if entry["error"] or not workloads[name]:
            continue
        for key in ("samples_ms", "device_samples_ms"):
            if key == "device_samples_ms" and key not in entry:
                continue
            values = entry[key]
            if len(values) != 30 or not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError("Invalid timing samples")


def run_unit(job, args, chip, seed, stage):
    directory = task_dir(job["task"])
    spec = json.loads((directory / "task.json").read_text())
    workloads = {w["id"]: w["timed"] for w in spec["workloads"]}
    labels = job["labels"]
    impl = {name: directory / f"{name}.py" for name in labels}
    if "id" in job:
        solution = stage / "solution.py"
        solution.write_bytes((args.runs / job["key"] / "solution.py").read_bytes())
        if digest(solution) != job["solution_sha256"] or list(findings(solution.read_text())):
            raise ValueError("Candidate hash or static scan failed")
        impl["solution"] = solution
    else:
        impl["solution"] = impl[labels[0]]
    env = pinned_env(chip)
    env.pop("TKB_SEED", None)
    env.setdefault("TKB_REF_CACHE", str(args.out / ".ref-cache"))
    files = {name: [] for name in impl}
    meta = dict(job=job, host=socket.gethostname(), chip=chip, start=time.time(), order=[], excluded={})
    for block in range(2):
        for label, index in schedule(labels, block):
            name = f"{label}{index}"
            path = stage / f"{name}.json"
            command = ["timeout", "1800", os.getenv("PY", sys.executable), "-m", "tkb.harness", str(directory),
                       "--impl", str(impl[label]), "--seed", str(seed), "--reps", "30", "--out", str(path)]
            started = time.time()
            with (stage / f"{name}.log").open("wb") as log:
                result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{name} exited {result.returncode}")
            run = json.loads(path.read_text())
            if run["task"] != job["task"] or run["seed"] != seed or run["impl"] != str(impl[label]):
                raise ValueError(f"{name} identity mismatch")
            check_process(run, workloads)
            files[label].append(path)
            meta["order"].append(dict(name=name, start=started, end=time.time()))
            if label == labels[0] and index == 1:
                repeat = any(x < 0.01 for w in run["workloads"].values() for x in w.get("device_samples_ms", []))
        if not repeat:
            break
    if any(digest(directory / name) != expected for name, expected in job["files"].items()):
        raise ValueError("Task files changed during scoring")
    for name in labels:
        _, error = score.load(files[name])
        if error:
            meta["excluded"][name] = error
    if labels[0] in meta["excluded"]:
        outcome = dict(rung=None, error="Invalid control or plain baseline", clock=None)
    else:
        extras = [(name, files[name]) for name in labels[1:] if name not in meta["excluded"]]
        outcome = score.score(files[labels[0]], files["solution"], extra_baselines=extras)
    meta["end"] = time.time()
    (stage / "meta.json").write_text(json.dumps(meta, indent=1))
    (stage / "score.json").write_text(json.dumps(outcome, indent=1))
    return outcome


def complete(folder, job, seed):
    if not folder.exists():
        return False
    meta = json.loads((folder / "meta.json").read_text())
    first = folder / (meta["order"][0]["name"] + ".json")
    if meta["job"] != job or json.loads(first.read_text())["seed"] != seed or not (folder / "score.json").exists():
        raise ValueError(f"Changed or incomplete unit at {folder}")
    return True


def worker(chip, todo, args, seed):
    failed = 0
    for job in todo:
        key = job["key"]
        folder = args.out / key
        claim = args.out / ".claims" / key.replace("/", "__")
        if complete(folder, job, seed):
            continue
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        stage = None
        try:
            if complete(folder, job, seed):
                continue
            folder.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=claim.name + ".", dir=args.out / ".staging"))
            print(socket.gethostname(), chip, key, "start", stage.name, flush=True)
            outcome = run_unit(job, args, chip, seed, stage)
            stage.rename(folder)
            print(socket.gethostname(), chip, key, outcome["rung"], outcome.get("clock"), flush=True)
        except (Exception, SystemExit) as exc:
            failed += 1
            reason = str(exc) if isinstance(exc, (ValueError, RuntimeError, SystemExit)) else type(exc).__name__
            print(socket.gethostname(), chip, key, "failed", reason.replace(str(seed), "<seed>"), stage, flush=True)
        finally:
            claim.rmdir()
    return failed


def report(queue, args):
    for phase, jobs in queue.items():
        done, pending, outcomes = [], [], Counter()
        for job in jobs:
            folder = args.out / job["key"]
            if (folder / "score.json").exists():
                done.append(json.loads((folder / "meta.json").read_text()))
                result = json.loads((folder / "score.json").read_text())
                outcomes[f'{result["clock"]}/R{result["rung"]}'] += 1
            else:
                pending.append(job)
        minimum = sum(len(schedule(j["labels"], 0)) for j in pending)
        elapsed = sum(m["end"] - m["start"] for m in done)
        seconds = elapsed / sum(len(m["order"]) for m in done) if done else args.seconds_per_process
        hours = minimum * seconds / args.workers / 3600
        print(phase, dict(done=len(done), outcomes=dict(outcomes), pending=len(pending),
                          processes=[minimum, minimum * 2], seconds_per_process=round(seconds, 1),
                          projected_hours=[round(hours, 2), round(2 * hours, 2)]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=["plan", "status", "aa", "extra-aa", "candidates", "all"], required=True)
    for name in ("manifest", "runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("tasks", "ids", "labels"):
        parser.add_argument("--" + name, type=lambda s: s.split(","), default=[])
    parser.add_argument("--chips", default="0,1,2,3")
    parser.add_argument("--workers", type=int, default=8, help="Total workers for ETA only")
    parser.add_argument("--seconds-per-process", type=float, default=120)
    args = parser.parse_args()
    args.out = args.out.resolve()
    queue = jobs(args)
    if args.phase == "plan":
        for job in queue["candidates"]:
            path = args.runs / job["key"] / "solution.py"
            if digest(path) != job["solution_sha256"] or list(findings(path.read_text())):
                raise ValueError(f"Hash or scan mismatch at {path}")
    if args.phase in ("plan", "status"):
        return report(queue, args)
    queue["candidates"].sort(key=lambda job: job["solution_sha256"])
    todo = queue["aa"] + queue["candidates"] if args.phase == "all" else queue[args.phase]
    chips = [int(c) for c in args.chips.split(",")]
    if not todo or min(chips) < 0 or len(chips) != len(set(chips)):
        parser.error("Expected matching jobs and distinct chip IDs")
    raw = (args.out / "seed").read_text().strip()
    if not raw.isdecimal() or not 0 <= int(raw) < 2**32:
        parser.error("Expected a private unsigned 32-bit seed")
    seed = int(raw)
    os.umask(0o077)
    for name in (".claims", ".staging"):
        (args.out / name).mkdir(exist_ok=True)
    with ThreadPoolExecutor(len(chips)) as pool:
        failures = sum(pool.map(lambda chip: worker(chip, todo, args, seed), chips))
    if failures:
        raise SystemExit(f"{failures} failed units. Inspect private staging logs before resuming.")


if __name__ == "__main__":
    main()
