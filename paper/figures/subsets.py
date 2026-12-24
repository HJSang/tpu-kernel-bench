"""Descriptive checks only. Run python3 subsets.py trials.json medians.json."""

import json
import sys
from itertools import combinations, product
from pathlib import Path

from effects import percentiles
from medians import verify
from paired_study import AGENTS, ROUNDS, metrics
from robustness import FAMILIES
from sensitivity import PLACEHOLDERS, PROVISIONAL

KEYS = ("missing", "correct", "gm", "gm_regression", "any_gain", "r3", "selective", "every")


def spread(records, medians):
    correct = {str(i): r for i, r in enumerate(records) if r["grade"] >= 1}
    if correct.keys() != medians.keys():
        raise ValueError("Median indices must match the passing trials")
    first, full, attempts, tasks = [], [], set(), set()
    for i, r in correct.items():
        verify(r, medians[i])
        base = medians[i]["baseline"]
        if len(base) != 4 or r["clock"] != "device":
            continue
        for w, source in enumerate(r["source"]):
            if source != "baseline":
                continue
            # Baseline processes 1 and 2 bracket the first block, 3 and 4 the second.
            times = [proc[w][1] for proc in base]
            first.append(max(times[:2]) / min(times[:2]))
            full.append(max(times) / min(times))
            attempts.add(i)
            tasks.add(r["task"])

    def describe(values):
        return dict(n=len(values), above=sum(x > 1.02 for x in values),
                    **(percentiles(values, (50, 95)) or dict(p50=None, p95=None)))

    return dict(tasks=len(tasks), attempts=len(attempts), first=describe(first), full=describe(full),
                crossed=sum(x <= 1.02 < y for x, y in zip(first, full)))


def summarize(rows, tasks):
    def counts(selected):
        return dict(attempts=len(selected), **{k: sum(r[k] for r in selected) for k in KEYS})

    def agent(a, subset):
        selected = [r for r in rows if r["agent"] == a and r["task"] in subset]
        result = counts(selected)
        for k in ("correct", "r3"):
            result[k + "_at3"] = len({r["task"] for r in selected if r[k]})
        return result

    agents = {a: agent(a, tasks) for a in AGENTS}
    pairs = []
    for a, b in combinations(AGENTS[:3], 2):
        failed = {r["task"] for r in rows if r["agent"] in (a, b) and not r["correct"]}
        shared = tasks - failed
        pairs.append(dict(tasks=len(shared), agents={k: agent(k, shared) for k in (a, b)}))
    return dict(tasks=len(tasks), overall=counts([r for r in rows if r["task"] in tasks]),
                agents=agents, pairs=pairs)


def analyze(records, medians):
    tasks = {t for group in FAMILIES.values() for t in group.split()}
    keys = {(r["agent"], r["task"], r["round"]) for r in records}
    if len(tasks) != 52 or len(keys) != len(records) or keys != set(product(AGENTS, tasks, ROUNDS)):
        raise ValueError("Expected one record per agent, task and round")
    rows = [dict(agent=r["agent"], task=r["task"], **metrics(r)) for r in records]
    host = {r["task"] for r in records if r["clock"] == "host"}
    retained = tasks - host - PLACEHOLDERS - PROVISIONAL - {"rope_llama3"}
    plain = {t for t in tasks if {s for r in records if r["task"] == t for s in r["source"]} == {"baseline"}}
    routers = set(FAMILIES["routing"].split())
    if (len(retained), len(plain), len(tasks - routers)) != (43, 44, 49):
        raise ValueError("Unexpected task populations")
    groups = dict(primary=tasks, retained=retained, plain=plain, retained_plain=retained & plain,
                  without_routers=tasks - routers)
    return dict(subsets={name: summarize(rows, group) for name, group in groups.items()},
                spread=spread(records, medians))


if __name__ == "__main__":
    trials, medians = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(analyze(trials, medians), indent=2))
