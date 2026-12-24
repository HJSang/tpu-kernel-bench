"""Descriptive shared-task effects. Run python3 paired_effects.py trials.json.

Quartiles are inclusive [Q1, median, Q3]. Paired differences subtract B from A.
"""

import json
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import fmean, geometric_mean, quantiles

from paired_study import AGENTS, DEV, ROUNDS, metrics

MEASURES = ("best", "worst", "gated_gm")


def quartiles(values):
    if not values:
        return None
    return quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3


def attempt(row):
    flags = metrics(row)
    if not flags["correct"]:
        return None
    s = row["ratio"]
    if len(row["source"]) != len(s) or len(set(row["source"])) != 1:
        raise ValueError("Expected a single comparator across the timed workloads")
    return dict(best=max(s), worst=min(s), gated_gm=geometric_mean(s) if row["grade"] >= 2 else 1.0,
                source=row["source"][0], fast_1_5=flags["1.5"], fast_2=flags["2"])


def summarize(data, tasks, a, b):
    agents, means = {}, {}
    for agent in (a, b):
        runs = [[data[agent, t, i] for i in ROUNDS] for t in tasks]
        pool = [r for group in runs for r in group]
        scores = {k: quartiles([r[k] for r in pool]) for k in MEASURES}
        agents[agent] = dict(**scores, geomean_of_gated=geometric_mean(r["gated_gm"] for r in pool) if pool else None,
                             fast_1_5=sum(r["fast_1_5"] for r in pool), fast_2=sum(r["fast_2"] for r in pool))
        means[agent] = {k: [fmean(r[k] for r in group) for group in runs] for k in MEASURES}
    differences = {k: quartiles([x - y for x, y in zip(means[a][k], means[b][k])]) for k in MEASURES}
    return dict(tasks=len(tasks), attempts_per_agent=len(tasks) * len(ROUNDS), agents=agents, a_minus_b=differences)


def analyze(rows):
    tasks = sorted({r["task"] for r in rows})
    data = {(r["agent"], r["task"], r["round"]): attempt(r) for r in rows}
    if len(tasks) != 52 or DEV.intersection(tasks):
        raise ValueError("Expected 52 primary tasks outside development")
    if len(rows) != len(data) or data.keys() != set(product(AGENTS, tasks, ROUNDS)):
        raise ValueError("Expected one trial per primary task, agent and round")
    pairs = []
    for a, b in combinations(AGENTS[:3], 2):
        shared = [t for t in tasks if all(data[x, t, i] is not None for x in (a, b) for i in ROUNDS)]
        plain = [t for t in shared if all(data[x, t, i]["source"] == "baseline" for x in (a, b) for i in ROUNDS)]
        pairs.append(dict(a=a, b=b, shared=summarize(data, shared, a, b), plain=summarize(data, plain, a, b)))
    return pairs


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
