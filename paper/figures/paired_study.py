"""Analyze the 780 primary attempts. Use analyze(records) or pass a JSON file on the command line.

Each record gives agent, task, round, grade, clock, aligned ratio, tau, gamma lists
and the host, plain and taskwide replay grades. Other fields are ignored.
Pairs compare A minus B. Counts are integers. Differences and intervals are proportions.
"""

import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import isfinite
from pathlib import Path
from random import Random
from statistics import geometric_mean

AGENTS = ("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek")
ROUNDS = (1, 2, 3)
P = (1, 1.1, 1.25, 1.5, 2, 5)
DEV = {"rmsnorm_eps1e-6", "router_softmax_topk_renorm", "attention_decode_gqa",
       "swiglu_mlp", "qwen3_4b_layer_decode", "dense_decoder_stack_decode"}


def metrics(row):
    """Apply each alternative rule to the same timed workloads, preserving their order."""
    grade, clock = row["grade"], row["clock"]
    s, t, g = row["ratio"], row["tau"], row["gamma"]
    if type(grade) is not int or grade not in range(-1, 4) or clock not in (None, "host", "device"):
        raise ValueError("Invalid grade or clock")
    if not all(isinstance(v, list) for v in (s, t, g)):
        raise ValueError("Expected aligned ratio, tau and gamma lists")
    values = dict(n=1, missing=grade == -1, correct=grade >= 1, device_timed=False, host_timed=False,
                  any_gain=False, r3=False, every=False, selective=False, gm=False, gm_regression=False, strict_5=False)
    for key in ("host", "plain", "taskwide"):
        if type(row[key]) is not int or row[key] not in range(-1, 4):
            raise ValueError(f"Invalid replay grade for {key}")
        values[key] = row[key] == 3
    values.update({str(p): False for p in P})
    if grade <= 0:
        if s or t or g:
            raise ValueError("Failed attempts must have empty timings")
        return values
    if clock is None or not (len(s) == len(t) == len(g) > 0):
        raise ValueError("Correct attempts require a clock and aligned nonempty timings")
    if not all(isfinite(x) and x > 0 for x in s + t + g) or any(y < 1.02 or z < y for y, z in zip(t, g)):
        raise ValueError("Invalid speedup or noise threshold")
    gains = [x > z for x, z in zip(s, g)]
    safe = all(x >= 1 / y for x, y in zip(s, t))
    if grade != (1 if not safe else 3 if any(gains) else 2):
        raise ValueError("Grade disagrees with the supplied timing summaries")
    gm = geometric_mean(s) > 1
    # Require a larger gain without relaxing the original no-regression condition.
    selective = grade == 3 and not all(gains)
    gain_5 = any(x > max(1.05, z) for x, z in zip(s, g))
    values[f"{clock}_timed"] = True
    for p in P:
        values[str(p)] = safe and any(x > max(p, z) for x, z in zip(s, g))
    values.update(any_gain=any(gains), r3=grade == 3, every=all(gains), gm=gm,
                  selective=selective, gm_regression=gm and not safe, strict_5=safe and gain_5)
    return values


def totals(rows, rates=False):
    counts = Counter()
    for row in rows:
        counts.update(row)
    result = dict(counts)
    if rates:
        result["fast_p"] = {str(p): result.pop(str(p)) / result["n"] for p in P}
    return result


def exact_p(d):
    """Two-sided task-level sign flips under independent exchangeability of paired labels."""
    ways = Counter({0: 1})
    for delta in d:
        new = Counter()
        for total, freq in ways.items():
            new[total + delta] += freq
            new[total - delta] += freq
        ways = new
    observed = abs(sum(d))
    tail = sum(freq for total, freq in ways.items() if abs(total) >= observed)
    return Fraction(tail, 2 ** len(d))


def contrast(tasks, a, b, metric):
    # Each task contributes one paired count difference from its three intact rounds.
    x = [a[t][metric] for t in tasks]
    y = [b[t][metric] for t in tasks]
    d = [i - j for i, j in zip(x, y)]
    m, n = len(tasks), len(tasks) * len(ROUNDS)
    rng = Random(20261215)
    draws = sorted(sum(rng.choices(d, k=m)) / n for _ in range(10000))
    wins, losses = sum(i > 0 for i in d), sum(i < 0 for i in d)
    return dict(tasks=m, n=n, hits_a=sum(x), hits_b=sum(y), wins=wins, ties=m-wins-losses,
                losses=losses, diff=sum(d) / n, ci=[draws[249], draws[9749]], p=exact_p(d))


def held_out(tasks, a, b):
    """Pool eligible task-round pairs descriptively. The three screening sets overlap."""
    test = [(a[t][r], b[t][r]) for t in tasks for r in ROUNDS
            if all(a[t][j]["correct"] and b[t][j]["correct"] for j in ROUNDS if j != r)]
    out = dict(n=len(test))
    for metric in ("correct", "r3"):
        for i, side in enumerate(("a", "b")):
            hits = sum(pair[i][metric] for pair in test)
            out[f"{metric}_{side}"] = hits
            out[f"{metric}_rate_{side}"] = hits / len(test) if test else None
    return out


def analyze(records):
    """Post hoc analysis. Adjust all five endpoints across all ten pairs as one Holm family."""
    data = {a: {} for a in AGENTS}
    for row in records:
        a, t, r = row["agent"], row["task"], row["round"]
        if a not in data or not isinstance(t, str) or not t or t in DEV or type(r) is not int or r not in ROUNDS:
            raise ValueError(f"Unexpected study key: {a}, {t}, {r}")
        runs = data[a].setdefault(t, {})
        if r in runs:
            raise ValueError(f"Duplicate study key: {a}, {t}, {r}")
        runs[r] = metrics(row)
    tasks = sorted({t for agent in data.values() for t in agent})
    if len(tasks) != 52 or any(len(agent.get(t, {})) != 3 for agent in data.values() for t in tasks):
        raise ValueError("Expected 52 primary tasks, five agents and three rounds in each cell")
    by_task = {a: {t: totals(data[a][t].values()) for t in tasks} for a in AGENTS}
    agents = {a: totals(by_task[a].values(), rates=True) for a in AGENTS}
    pairs = []
    conditional = ("r3", "any_gain", "every", "selective")
    for a, b in combinations(AGENTS, 2):
        x, y = by_task[a], by_task[b]
        shared = [t for t in tasks if x[t]["correct"] == y[t]["correct"] == len(ROUNDS)]
        if not shared:
            raise ValueError(f"No jointly solved tasks for {a} and {b}")
        counts = dict(a=totals((x[t] for t in shared), rates=True),
                      b=totals((y[t] for t in shared), rates=True))
        effects = {key: contrast(shared, x, y, key) for key in conditional}
        pairs.append(dict(a=a, b=b, correct=contrast(tasks, x, y, "correct"), **effects,
                          shared=counts, held_out=held_out(tasks, data[a], data[b])))
    tests = [pair[k] for pair in pairs for k in ("correct", *conditional)]
    bound = 0
    for i, test in enumerate(sorted(tests, key=lambda x: x["p"])):
        bound = max(bound, (len(tests) - i) * test["p"])
        test["p_holm"] = float(min(1, bound))
        test["p"] = float(test["p"])
    return dict(agents=agents, pairs=pairs)


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
