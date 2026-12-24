"""One post hoc Holm adjustment across all 150 tests. Run python3 unified.py trials.json."""

import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import clustered
import paired_study
import robustness


def additional_checks(records, checks):
    family = checks["family"]
    retained = set(checks["retained"])
    plain = retained.intersection(checks["plain"])
    correct, wins = Counter(), Counter()
    for row in records:
        key = row["agent"], row["task"]
        flags = paired_study.metrics(row)
        correct[key] += flags["correct"]
        wins[key] += flags["r3"]
    tests = []
    rounds = len(paired_study.ROUNDS)
    for a, b in combinations(paired_study.AGENTS, 2):
        shared = {t for t in retained if correct[a, t] == correct[b, t] == rounds}
        subsets = dict(unconditional=set(family), retained=shared, retained_plain=shared & plain)
        for label, subset in subsets.items():
            deltas = Counter()
            for t in sorted(subset):
                deltas[family[t]] += wins[a, t] - wins[b, t]
            d = list(deltas.values())
            x, y = (sum(wins[agent, t] for t in subset) for agent in (a, b))
            n = len(subset) * rounds
            tests.append(dict(a=a, b=b, check=label, tasks=len(subset), n=n, hits_a=x, hits_b=y,
                              diff=(x-y)/n if n else None, family_deltas=dict(deltas), units=len(d),
                              wins=sum(v > 0 for v in d), ties=d.count(0), losses=sum(v < 0 for v in d),
                              p=paired_study.exact_p(d) if n else None))
    return dict(tests=tests, retained_plain=sorted(plain))


def analyze(records):
    paired = paired_study.analyze(records)
    checks = robustness.analyze(records)
    split = clustered.analyze(records)
    extra = additional_checks(records, checks)
    outcomes = ("correct", "r3", "any_gain", "selective", "every")
    primary = [pair[k] for pair in paired["pairs"] for k in outcomes]
    groups = (primary, checks["tests"], split["tests"], extra["tests"])
    if tuple(map(len, groups)) != (50, 50, 20, 30):
        raise ValueError("Unexpected number of tests in the manuscript")
    tests = [row for group in groups for row in group]
    # Each raw probability is a multiple of 2**-52 or coarser, exact in binary64.
    ordered = sorted(tests, key=lambda r: r["p"] if r["p"] is not None else 2)
    bound = 0
    for i, row in enumerate(ordered):
        row["p_holm"] = None
        if row["p"] is not None:
            p = Fraction(row["p"])
            bound = max(bound, (len(tests) - i) * p)
            row["p_holm"] = float(min(1, bound))
            row["p"] = float(p)
    return dict(paired=paired, robustness=checks, clustered=split, additional=extra)


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
