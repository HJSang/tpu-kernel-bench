"""Run python3 effects.py trials.json. A singleton has the same value at every percentile."""

import json
import sys
from itertools import product
from pathlib import Path
from statistics import quantiles

from paired_study import AGENTS, DEV, ROUNDS, metrics


def percentiles(values, points):
    if not values:
        return None
    cuts = quantiles(values, n=100, method="inclusive") if len(values) > 1 else [values[0]] * 99
    return {f"p{p}": cuts[p - 1] for p in points}


def thresholds(values):
    if not values:
        return None
    at_floor = values.count(1.02)
    return dict(n=len(values), at_floor=at_floor, fraction_at_floor=at_floor / len(values),
                maximum=max(values), **percentiles(values, (50, 90, 95, 99)))


def speedups(rows):
    points = (25, 50, 75)
    return dict(n=len(rows), best=percentiles([max(r["ratio"]) for r in rows], points),
                worst=percentiles([min(r["ratio"]) for r in rows], points))


def analyze(rows):
    tasks = {r["task"] for r in rows}
    keys = {(r["task"], r["agent"], r["round"]) for r in rows}
    if len(tasks) != 52 or tasks & DEV or len(keys) != len(rows) or keys != set(product(tasks, AGENTS, ROUNDS)):
        raise ValueError("Expected one trial per primary task, agent and round")
    correct = [dict(r, flags=flags) for r in rows if (flags := metrics(r))["correct"]]
    for r in correct:
        if len(r["source"]) != len(r["ratio"]) or len(set(r["source"])) != 1:
            raise ValueError("Each submission must have one winning comparator across all workloads")
    workloads = {}
    for clock in ("all", "device", "host"):
        subset = [r for r in correct if clock == "all" or r["clock"] == clock]
        workloads[clock] = {k: thresholds([x for r in subset for x in r[k]]) for k in ("tau", "gamma")}

    agents = {}
    for a in AGENTS:
        wins = [r for r in correct if r["agent"] == a and r["flags"]["r3"]]
        agents[a] = dict(
            selective=speedups([r for r in wins if r["flags"]["selective"]]),
            every=speedups([r for r in wins if r["flags"]["every"]]),
            plain=speedups([r for r in wins if r["source"][0] == "baseline"]),
            non_plain=speedups([r for r in wins if r["source"][0] != "baseline"]),
            shipped=speedups([r for r in wins if r["source"][0] == "shipped"]),
        )
    return dict(workloads=workloads, agents=agents)


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
