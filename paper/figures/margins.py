"""Relax only the regression test. Run python3 margins.py trials.json next to paired_study.py."""

import json
import sys
from itertools import combinations, product
from pathlib import Path
from statistics import median, quantiles

from paired_study import AGENTS, DEV, ROUNDS, metrics

FLOORS = (1.02, 1.05, 1.10, 1.20)


def summarize(rows):
    gains = [r for r in rows if r["flags"]["any_gain"]]
    rejected = [r for r in gains if not r["flags"]["r3"]]
    selective = [r for r in gains if r["flags"]["selective"]]
    # Keep the original gain decisions and any wider workload-specific noise allowances.
    wins = {f"{f:.2f}": sum(all(s >= 1 / max(t, f) for s, t in zip(r["ratio"], r["tau"]))
                            for r in gains) for f in FLOORS}
    if wins["1.02"] != len(gains) - len(rejected):
        raise ValueError("Original regression floor must recover recorded R3")
    worst = [min(r["ratio"]) for r in rejected]
    delay = [100 * (1 / s - 1) for s in worst]
    quartiles = None
    if delay:
        quartiles = quantiles(delay, n=4, method="inclusive") if len(delay) > 1 else [delay[0]] * 3
    above = {str(p): sum(s < 1 / (1 + p / 100) for s in worst) for p in (5, 10, 20)}
    close = sum(all(.99 <= s <= 1.01 for s, g in zip(r["ratio"], r["gamma"]) if s <= g)
                for r in selective)
    peaks = [max(r["ratio"]) for r in selective]
    return dict(attempts=len(rows), any_gain=len(gains), wins_by_floor=wins, rejected=len(rejected),
                worst_latency_pct_quartiles=quartiles, worst_latency_pct_above=above,
                selective=len(selective), selective_all_other_within_1pct=close,
                selective_median_peak=median(peaks) if peaks else None)


def analyze(records):
    tasks = {r["task"] for r in records}
    data = {(r["agent"], r["task"], r["round"]): dict(r, flags=metrics(r)) for r in records}
    if len(tasks) != 52 or tasks & DEV or len(data) != len(records) or data.keys() != set(product(AGENTS, tasks, ROUNDS)):
        raise ValueError("Expected one trial for each primary task, agent and round")

    def subset(selected, agents):
        return dict(tasks=len(selected), agents={
            a: summarize([data[a, t, i] for t in sorted(selected) for i in ROUNDS]) for a in agents})

    report = dict(primary=subset(tasks, AGENTS), pairs=[])
    for pair in combinations(AGENTS[:3], 2):
        shared = {t for t in tasks if all(data[a, t, i]["flags"]["correct"] for a in pair for i in ROUNDS)}
        report["pairs"].append(subset(shared, pair))
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
