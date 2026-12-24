"""Descriptive family checks. Run python influence.py portable.json phase-cost.json."""
from collections import defaultdict
from itertools import product
import json
from math import exp, fsum, isclose, isfinite, log
from pathlib import Path
import random
from statistics import fmean, quantiles
import sys

SEED, DRAWS = 20261220, 10000
MIXES = (16, 1024)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def outcome(trials, key, i, phases):
    if i is None:
        return 0.0, False, {d: 0.0 for d in MIXES}
    trial = trials[i]
    require((trial["task"], trial["agent"]) == key, "Trial identity mismatch")
    row = trial["unit"]["recorded"]
    if row["rung"] is None:
        return None
    require(row["clock"] == "device" and row["rung"] in (1, 2, 3), "Invalid trial")
    b, c = row["fastest_baseline_ms"], row["solution_ms"]
    require(b and b.keys() == c.keys(), "Unpaired workloads")
    require(all(isfinite(x) and x > 0 for t in (b, c) for x in t.values()), "Invalid latency")
    speeds = [b[w] / c[w] for w in b]
    costs = {}
    if phases:
        p, q = phases
        require({p, q} == b.keys() and "prefill" in p and "decode" in q, "Wrong phases")
        costs = {d: log((c[p] + d*c[q]) / (b[p] + d*b[q])) for d in MIXES}
    return fmean(map(log, speeds)), min(speeds) < 1 / 1.05, costs

def blocks(rows):
    groups = defaultdict(list)
    for family, change in rows:
        groups[family].append(change)
    return {f: (fsum(groups[f]), len(groups[f])) for f in sorted(groups)}


def estimate(rows):
    units = list(blocks(rows).values())
    def ratio(sample):
        return exp(fsum(s for s, _ in sample) / sum(n for _, n in sample))
    rng = random.Random(SEED)
    draws = [ratio(rng.choices(units, k=len(units))) for _ in range(DRAWS)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return dict(n=len(rows), families=len(units), floor_over_mean=ratio(units), descriptive95=[cuts[0], cuts[-1]])


def symmetry(rows):
    totals = {f: total for f, (total, _) in blocks(rows).items()}
    values = list(totals.values())
    observed = fsum(values)
    signs = product((-1, 1), repeat=len(values))
    extreme = sum(abs(fsum(s*v for s, v in zip(pattern, values))) >= abs(observed) for pattern in signs)
    total = 2 ** len(values)
    return dict(by_family=totals, observed_sum=observed, families=len(values), nonzero=sum(v != 0 for v in values),
                assignments=total, extreme=extreme, raw_two_sided=extreme / total)


def analyze(data, phase):
    trials = {t["id"]: t for t in data["trials"]}
    require(len(trials) == len(data["trials"]) == 206, "Trial inventory mismatch")
    families, workloads = data["family"], phase["workloads"]
    grid = {(task, a) for task in families for a in "ABCDE"}
    require(len(grid) == len(data["choices"]) == 260 and len(workloads) == 15
            and len(set(families.values())) == 12, "Wrong grid")
    speed, changed, events = [], [], []
    costs = {d: {"all": [], "changed": []} for d in MIXES}
    for r in data["choices"]:
        key = (r["task"], r["agent"])
        grid.remove(key)
        f, phases = families[r["task"]], workloads.get(r["task"])
        m, h = (outcome(trials, key, r[k], phases) for k in ("best", "simple"))
        diff = r["best"] != r["simple"]
        if m is None or h is None:
            require(not diff and not phases, "Unresolved change or phase")
            continue
        pair = (f, h[0] - m[0])
        speed.append(pair)
        events.append((f, m[1] - h[1]))
        if diff:
            changed.append(pair)
        if phases:
            for d in MIXES:
                value = (f, h[2][d] - m[2][d])
                costs[d]["all"].append(value)
                if diff:
                    costs[d]["changed"].append(value)
    require((len(speed), len(changed)) == (250, 10), "Wrong paired counts")
    latency = {d: {k: estimate(v) for k, v in groups.items()} for d, groups in costs.items()}
    for d, groups in latency.items():
        for k, result in groups.items():
            target = phase[k]["costs"][str(d)]["floor_over_mean"]
            require(result["n"] == phase[k]["n"] and isclose(result["floor_over_mean"], target), "Phase mismatch")
    return dict(bootstrap_seed=SEED, draws=DRAWS, speedup=dict(all=estimate(speed), changed=estimate(changed)),
                normalized_latency=latency, sign_diagnostic="Exploratory independent family signs, unadjusted",
                severe_mean_minus_floor=symmetry(events), log_speed_floor_minus_mean=symmetry(speed))


if __name__ == "__main__":
    _, portable, phases = sys.argv
    report = analyze(json.loads(Path(portable).read_text()), json.loads(Path(phases).read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
