"""Export: python3 medians.py trials.json --export /path/to/archived-study > medians.json
Verify: python3 medians.py trials.json medians.json
Keys are zero-based trial indices. Each group lists processes, then workloads in trial
order, then [host, device] median milliseconds. Null means no device timing.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

EXTRAS = ("shipped", "chunked_xla", "scan_xla")


def positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def export(root, trial):
    task, agent, rnd = trial["task"], trial["agent"], trial["round"]
    if any(Path(s).name != s or s in ("", "..") for s in (task, agent)) or rnd not in (1, 2, 3):
        raise ValueError("Invalid archive key")
    folder = root / f"r{rnd}" / task / agent
    extra = root / "comparators" / task
    names = trial["workload"]
    groups = {}
    for label in ("baseline", "solution", *EXTRAS):
        directory = extra if label in EXTRAS else folder
        paths = sorted(directory.glob(f"{label}[1-4].json"))
        if not paths and label in EXTRAS:
            continue
        if len(paths) not in ((2,) if label in EXTRAS else (2, 4)):
            raise ValueError("Unexpected process count")
        runs = [json.loads(p.read_text())["workloads"] for p in paths]
        if label in EXTRAS and any(w["error"] for run in runs for w in run.values()):
            continue
        groups[label] = []
        for run in runs:
            if any(w["error"] for w in run.values()) or sorted(k for k in run if run[k].get("samples_ms")) != names:
                raise ValueError("Incorrect run or mismatched workloads")
            process = []
            for name in names:
                host = run[name]["samples_ms"]
                device = run[name].get("device_samples_ms", [])
                if not all(positive(x) for x in host + device):
                    raise ValueError("Invalid latency")
                process.append([median(host), median(device) if device else None])
            groups[label].append(process)
    return groups


def replay(groups, column, plain=False):
    sources = ["baseline"] + ([] if plain else [k for k in EXTRAS if k in groups])
    out = dict(source=[], ratio=[], tau=[], gamma=[])
    for w in range(len(groups["baseline"][0])):
        times = {k: [proc[w][column] for proc in runs] for k, runs in groups.items()}
        best = min(sources, key=lambda k: median(times[k]))
        base, sol = times[best], times["solution"]
        tau = max(1.02, max(base) / min(base))
        out["source"].append(best)
        out["ratio"].append(median(base) / median(sol))
        out["tau"].append(tau)
        out["gamma"].append(max(tau, max(sol) / min(sol)))
    return out


def grade(result, taskwide=False):
    floor = max(result["tau"]) if taskwide else 1.02
    if any(x < 1 / max(t, floor) for x, t in zip(result["ratio"], result["tau"])):
        return 1
    return 3 if any(x > max(g, floor) for x, g in zip(result["ratio"], result["gamma"])) else 2


def verify(trial, groups):
    size = len(trial["workload"])
    n = len(groups["baseline"])
    if not size or n not in (2, 4) or len(groups["solution"]) != n:
        raise ValueError("Unpaired processes or empty workloads")
    device = True
    for label, runs in groups.items():
        if label not in ("baseline", "solution") and (label not in EXTRAS or len(runs) != 2):
            raise ValueError("Invalid comparator group")
        for proc in runs:
            if len(proc) != size:
                raise ValueError("Incomplete workload coverage")
            for host, chip in proc:
                if not positive(host) or (chip is not None and not positive(chip)):
                    raise ValueError("Invalid process median")
                device = device and chip is not None
    chosen = int(device)
    result = replay(groups, chosen)
    result.update(clock="device" if device else "host", grade=grade(result), taskwide=grade(result, True),
                  host=grade(replay(groups, 0)), plain=grade(replay(groups, chosen, plain=True)))
    for key, value in result.items():
        if trial[key] != value:
            raise ValueError(f"Mismatch in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("medians", type=Path, nargs="?")
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if bool(args.medians) == bool(args.export):
        parser.error("Choose either a medians file or --export ARCHIVE")
    rows = json.loads(args.trials.read_text())
    correct = {str(i): r for i, r in enumerate(rows) if r["grade"] >= 1}
    if len(rows) != 780 or len(correct) != 623:
        raise ValueError("Expected 623 correct submissions among 780 primary attempts")
    data = ({i: export(args.export, r) for i, r in correct.items()} if args.export
            else json.loads(args.medians.read_text()))
    if data.keys() != correct.keys():
        raise ValueError("Trial indices differ")
    for i, trial in correct.items():
        try:
            verify(trial, data[i])
        except ValueError as error:
            raise ValueError(f"Trial {i}: {error}") from error
    if args.export:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")))
    else:
        print(f"Verified {len(correct)} correct submissions and all four scoring rules.")


if __name__ == "__main__":
    main()
