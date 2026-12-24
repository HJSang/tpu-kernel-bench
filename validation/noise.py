"""python noise.py portable.json stress-data.json calls.json followups.json

Percentiles use inclusive interpolation. Each trace here is one process-workload series
of 30 profiled calls. Selections, process groups, repeat counts and failures stay fixed.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, quantiles, stdev
import sys


def require(ok):
    if not ok:
        raise ValueError("Inconsistent retest records")


def check(row, saved):
    reduced = deepcopy(row)
    for processes in reduced["unit"]["runs"].values():
        for p in processes:
            for w, (host, device, width) in p["times"].items():
                for values in (host, device):
                    require(len(values) == 30 and all(type(x) in (int, float) and isfinite(x) and x > 0 for x in values))
                p["times"][w] = [median(host), median(device), width]
    reduced["unit"]["recorded"] = saved["unit"]["recorded"]
    require(reduced == saved)


def distribution(values):
    q = quantiles(values, n=100, method="inclusive")
    return dict(p05=q[4], p50=q[49], p95=q[94], p99=q[98], maximum=max(values))


def variation(series):
    stats = defaultdict(list)
    for v in series:
        m = median(v)
        drift = 100 * (median(v[15:]) / median(v[:15]) - 1)
        stats["drift_pct"].append(drift)
        stats["abs_drift_pct"].append(abs(drift))
        stats["abs_drift12_pct"].append(100 * abs(median(v[-12:]) / median(v[:12]) - 1))
        stats["mad_pct"].append(100 * median(abs(x - m) for x in v) / m)
        stats["cv_pct"].append(100 * stdev(v) / mean(v))
        stats["p95_over_median_pct"].append(100 * (distribution(v)["p95"] / m - 1))
        stats["max_over_median_pct"].append(100 * (max(v) / m - 1))
    return dict(n=len(series), drift_over_5=sum(x > 5 for x in stats["abs_drift_pct"]),
                **{key: distribution(values) for key, values in stats.items()})


def replay(unit, section=None):
    runs, labels = unit["runs"], unit["labels"]
    eligible = [k for k in labels if not any(p["failed"] for p in runs[k])]
    if labels[0] not in eligible:
        return dict(original="NA", symmetric="NA", severe=None)
    require(not any(p["failed"] for p in runs["solution"]))
    speeds, tau, gamma, winners = {}, {}, {}, {}
    for w in runs[labels[0]][0]["times"]:
        def times(k):
            values = [p["times"][w][1] for p in runs[k]]
            return values if section is None else [median(v[section]) for v in values]

        winner = min(eligible, key=lambda k: median(times(k)))
        winners[w] = "baseline" if winner == labels[0] else winner
        b, c = times(winner), times("solution")
        speeds[w] = median(b) / median(c)
        tau[w] = max(1.02, max(b) / min(b))
        gamma[w] = max(tau[w], max(c) / min(c))

    def grade(limit):
        if any(speeds[w] < 1 / limit[w] for w in speeds):
            return "R1"
        return "R3" if any(speeds[w] > gamma[w] for w in speeds) else "R2"

    if section is None:
        saved = unit["recorded"]
        require(saved["clock"] == "device" and grade(tau) == f"R{saved['rung']}")
        require((speeds, tau, gamma, winners) == tuple(saved[k] for k in
                ("speedup", "noise_threshold", "faster_threshold", "fastest_baseline")))
    worst = min(speeds, key=speeds.get)
    return dict(original=grade(tau), symmetric=grade(gamma), severe=speeds[worst] < 1 / 1.05,
                worst=worst, latency_pct=100 * (1 / speeds[worst] - 1), tau=tau[worst], gamma=gamma[worst])


def policies(results, choices):
    lookup = {**results, None: dict(original="keep", symmetric="keep", severe=False)}
    pairs = [(c["best"], c["simple"]) for c in choices]
    known = [pair for pair in pairs if all(lookup[i]["severe"] is not None for i in pair)]
    out = dict(paired=len(known), excluded=len(pairs) - len(known))
    for name, ids in zip(("mean", "floor"), zip(*known)):
        rows = [lookup[i] for i in ids]
        out[name] = dict(above5=sum(r["severe"] for r in rows),
                         above5_ids=[i for i in ids if lookup[i]["severe"]],
                         original=Counter(r["original"] for r in rows),
                         symmetric=Counter(r["symmetric"] for r in rows),
                         changed_ids=[i for i in ids if lookup[i]["original"] != lookup[i]["symmetric"]])
    return out


def analyze(data, stress, calls, followups):
    choices = data["choices"]
    require(len(choices) == len({(c["task"], c["agent"]) for c in choices}) == 260)
    traces, valid = [], []
    for key, n in (("trials", 206), ("controls", 66)):
        require(len(data[key]) == len(calls[key]) == n)
        for row, saved in zip(calls[key], data[key]):
            check(row, saved)
            for group in row["unit"]["runs"].values():
                for p in group:
                    for _, device, _ in p["times"].values():
                        traces.append(device)
                        if not p["failed"]:
                            valid.append(device)
    report = dict(all_series=variation(traces), passing_processes=variation(valid))
    full = {r["id"]: replay(r["unit"]) for r in data["trials"]}
    require(len(full) == 206)
    report["full"] = policies(full, choices)
    for key, span in (("first15", slice(15)), ("last15", slice(15, None)),
                      ("first12", slice(12)), ("last12", slice(-12, None))):
        results = {r["id"]: replay(r["unit"], span) for r in calls["trials"]}
        report[key] = policies(results, choices)
    for key, controls in (("ragged", stress["controls"]), ("ragged_repeat", followups["repeats"])):
        aa, = [r for r in controls if r["task"] == "ragged_paged_attention" and r.get("label") == "shipped"]
        report[key] = replay(aa["unit"])
    return report


if __name__ == "__main__":
    inputs = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
    print(json.dumps(analyze(*inputs), indent=2, allow_nan=False))
