"""Reproduce the exploratory policy replay.
Run with PYTHONPATH=validation:paper/figures and the analysis directory of the supplement."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import geometric_mean

from freeze_choices import RULES, freeze
from medians import grade, replay, verify


def two_blocks(rows, data):
    allowed = {row["task"] for row in rows}
    for i, row in enumerate(rows):
        if row["grade"] < 1:
            continue
        groups = data[str(i)]
        verify(row, groups)
        if row["clock"] != "device" or set(groups) != {"baseline", "solution"} or len(groups["baseline"]) != 4:
            allowed.discard(row["task"])
    if len(allowed) != 12:
        raise ValueError("Changed two-block population")
    return allowed


def split(rows, data, allowed, start):
    partial, times = rows.copy(), data.copy()
    for i, row in enumerate(rows):
        if row["task"] in allowed and row["grade"] >= 1:
            times[str(i)] = {k: procs[start:start + 2] for k, procs in data[str(i)].items()}
            result = replay(times[str(i)], 1)
            partial[i] = dict(row, **result, grade=grade(result))
    choices = [c for c in freeze(partial, times) if c["task"] in allowed]
    return partial, choices


def summarize(choices, tested):
    totals, changed = {}, []
    for rule in RULES:
        chosen = [tested[c[rule]] for c in choices if c[rule] is not None]
        grades = Counter(r["grade"] for r in chosen)
        totals[rule] = dict(n=len(choices), selected=len(chosen), fallback=len(choices) - len(chosen),
                            regression=grades[1], tie=grades[2], gain=grades[3],
                            severe=sum(min(r["ratio"]) < 1 / 1.05 for r in chosen))
    for c in choices:
        if c["best"] == c["simple"]:
            continue
        pair = dict(task=c["task"], agent=c["agent"])
        for k in ("best", "simple"):
            i = c[k]
            pair[k] = None if i is None else dict(id=i, mean=geometric_mean(tested[i]["ratio"]),
                                                  worst_latency=1 / min(tested[i]["ratio"]), grade=tested[i]["grade"])
        changed.append(pair)
    fixed = sum(c["fixed"] != c["r3"] for c in choices)
    return dict(totals=totals, changed=changed, fixed_vs_adaptive=fixed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.data / "trials.json").read_text())
    data = json.loads((args.data / "medians.json").read_text())
    allowed = two_blocks(rows, data)
    first, early = split(rows, data, allowed, 0)
    last, late = split(rows, data, allowed, 2)
    print(json.dumps(dict(full=summarize(freeze(rows, data), rows), short_tasks=sorted(allowed),
                          forward=summarize(early, last), reverse=summarize(late, first)), indent=1))


if __name__ == "__main__":
    main()
