"""Freeze six selection policies on the archived trials before fresh timing."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, median

RULES = ("best", "gm5", "simple", "fixed", "r3", "agg")


def values(row, processes):
    column = {"device": 1, "host": 0}[row["clock"]]
    total_base = total_impl = 0.0
    for w, label in enumerate(row["source"]):
        base = median(p[w][column] for p in processes[label])
        impl = median(p[w][column] for p in processes["solution"])
        if abs(base / impl - row["ratio"][w]) > 1e-10:
            raise ValueError("Candidate or baseline timing does not match the archive")
        total_base += base
        total_impl += impl
    ratios = row["ratio"]
    g = geometric_mean(ratios)
    worst = min(ratios)
    total = total_base / total_impl
    return dict(best=g if g > 1 else 0, gm5=g if g > 1.05 else 0,
                simple=g if g > 1 and worst >= .95 else 0,
                fixed=g if g > 1 and worst >= 1 / 1.02 and max(ratios) > 1.02 else 0,
                r3=g if g > 1 and row["grade"] == 3 else 0,
                agg=total if total > 1.05 and worst >= .95 else 0)


def freeze(rows, medians):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["task"], row["agent"]].append(i)
    if len(groups) != 260 or len(medians) != 623:
        raise ValueError("Incomplete historical cohort")
    choices = []
    for (task, agent), ids in groups.items():
        if sorted(rows[i]["round"] for i in ids) != [1, 2, 3]:
            raise ValueError("Unexpected attempt numbers")
        scores = {i: values(rows[i], medians[str(i)]) for i in ids if rows[i]["grade"] >= 1}
        group = dict(task=task, agent=agent)
        for rule in RULES:
            eligible = [i for i, table in scores.items() if table[rule] > 0]
            group[rule] = max(eligible, key=lambda i: (scores[i][rule], -rows[i]["round"]), default=None)
        choices.append(group)
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with trials.json and medians.json")
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=Path, help="Private archive for materializing the execution manifest")
    args = parser.parse_args()
    rows = json.loads((args.data / "trials.json").read_text())
    choices = freeze(rows, json.loads((args.data / "medians.json").read_text()))
    ids = sorted({p[k] for p in choices for k in RULES if p[k] is not None})
    if len(ids) != 206 or len({rows[i]["task"] for i in ids}) != 52:
        raise ValueError("Unexpected selection")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "choices.json").open("x") as out:
        json.dump(choices, out, indent=1)
    if args.runs:
        manifest = []
        for i in ids:
            row = rows[i]
            path = args.runs / f"r{row['round']}" / row["task"] / row["agent"] / "solution.py"
            manifest.append(dict(id=i, task=row["task"], agent=row["agent"], round=row["round"],
                                 solution_sha256=sha256(path.read_bytes()).hexdigest()))
        with (args.out / "selection.json").open("x") as out:
            json.dump(manifest, out, indent=1)


if __name__ == "__main__":
    main()
