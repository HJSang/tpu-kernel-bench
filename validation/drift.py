"""python drift.py portable.json trials.json

Each observation is one matched trial and workload. Ratios are fresh speedup / historical
speedup. Loss means >5% higher latency, gain means >5% higher speed, both relative to baseline.
"""
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import median, quantiles
import sys

AGENTS = dict(zip(("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek"), "ABCDE"))


def require(ok):
    if not ok:
        raise ValueError("Inconsistent workload or process records")


def describe(xs):
    q = quantiles(xs, n=100, method="inclusive") if len(xs) > 1 else xs * 99
    return dict(min=min(xs), p05=q[4], p25=q[24], median=q[49], p75=q[74], p95=q[94], p99=q[98], max=max(xs))


def drift(pairs):
    ratio = [b / a for a, b in pairs]
    change = [100 * abs(x - 1) for x in ratio]
    flips = [(a, b) for a, b in pairs if (a - 1) * (b - 1) < 0]
    return dict(n=len(pairs), ratio=describe(ratio), absolute_pct=describe(change),
                change_over5=sum(x > 5 for x in change), sign_flips=len(flips),
                flips_with_change_over5=sum(abs(b / a - 1) > .05 for a, b in flips),
                gain_to_loss=sum(a > 1.05 and b < 1 / 1.05 for a, b in pairs),
                loss_to_gain=sum(a < 1 / 1.05 and b > 1.05 for a, b in pairs),
                loss_both=sum(a < 1 / 1.05 and b < 1 / 1.05 for a, b in pairs),
                loss_new=sum(b < 1 / 1.05 <= a for a, b in pairs),
                loss_resolved=sum(a < 1 / 1.05 <= b for a, b in pairs),
                gain_new=sum(a <= 1.05 < b for a, b in pairs),
                gain_resolved=sum(b <= 1.05 < a for a, b in pairs))


def spreads(unit, n):
    runs, labels, saved = unit["runs"], unit["labels"], unit["recorded"]
    eligible = [k for k in labels if not any(p["failed"] for p in runs[k][:n])]
    require(labels[0] in eligible and not any(p["failed"] for p in runs["solution"][:n]))
    gamma = {}
    for w in saved["speedup"]:
        times = {k: [p["times"][w][1] for p in runs[k][:n]] for k in eligible + ["solution"]}
        require(all(len(v) == n and all(isfinite(x) and x > 0 for x in v) for v in times.values()))
        winner = min(eligible, key=lambda k: median(times[k]))
        b, c = times[winner], times["solution"]
        gamma[w] = max(1.02, max(b) / min(b), max(c) / min(c))
        if n == len(runs["solution"]):
            require(saved["speedup"][w] == median(b) / median(c))
            require(saved["fastest_baseline"][w] == ("baseline" if winner == labels[0] else winner))
    if n == len(runs["solution"]):
        require(saved["clock"] == "device" and gamma == saved["faster_threshold"])
    return gamma


def trigger(rows, changes):
    first, full, repeated = set(), set(), set()
    flagged_workloads = workloads = 0
    for key, unit in rows.items():
        sizes = {len(g) for g in unit["runs"].values()}
        require(sizes in ({2}, {4}))
        if sizes == {4}:
            repeated.add(key)
        if max(spreads(unit, 2).values()) > 1.02:
            first.add(key)
        gamma = spreads(unit, sizes.pop())
        workloads += len(gamma)
        flagged_workloads += sum(x > 1.02 for x in gamma.values())
        if max(gamma.values()) > 1.02:
            full.add(key)

    def counts(ids):
        return dict(flagged=len(ids), already_repeated=len(ids & repeated), extra_repeats=len(ids - repeated),
                    ids=sorted(ids), changed={rule: sorted(ids & pool) for rule, pool in changes.items()})

    return dict(n=len(rows), repeated=len(repeated), workloads=workloads, flagged_workloads=flagged_workloads,
                first_block=counts(first), all_blocks=counts(full))


def analyze(data, history):
    trials = {t["id"]: t for t in data["trials"] if t["unit"]["recorded"]["rung"] is not None}
    controls = {t["task"] + "/" + t["label"]: t["unit"] for t in data["controls"]
                if t["unit"]["recorded"]["rung"] is not None}
    changed = [c for c in data["choices"] if c["best"] != c["simple"]]
    require((len(history), len(trials), len(controls), len(changed)) == (780, 196, 63, 10))
    pools = {rule: {c[k] for c in changed if c[k] is not None} for rule, k in (("mean", "best"), ("floor", "simple"))}
    require(all(pool <= trials.keys() for pool in pools.values()))
    groups = defaultdict(list)
    for i, trial in trials.items():
        old, new = history[i], trial["unit"]["recorded"]
        require((old["task"], AGENTS[old["agent"]], old["round"]) == (trial["task"], trial["agent"], trial["round"]))
        ratios = dict(zip(old["workload"], old["ratio"], strict=True))
        sources = dict(zip(old["workload"], old["source"], strict=True))
        require(len(ratios) == len(old["workload"]) and ratios.keys() == new["speedup"].keys())
        require(sources == new["fastest_baseline"] and old["clock"] in ("host", "device"))
        for w, a in ratios.items():
            b = new["speedup"][w]
            require(all(isfinite(x) and x > 0 for x in (a, b)))
            clock = old["clock"]
            kind = "plain" if sources[w] == "baseline" else "nonplain"
            for group in ("all", clock, kind, clock + "_" + kind):
                groups[group].append((a, b))
    require(len(groups["all"]) == 482)
    return dict(workloads={k: drift(v) for k, v in groups.items()},
                trials=trigger({i: t["unit"] for i, t in trials.items()}, pools), controls=trigger(controls, {}))


if __name__ == "__main__":
    portable, historical = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(analyze(portable, historical), indent=2, allow_nan=False))
