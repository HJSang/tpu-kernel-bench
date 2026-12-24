"""Post hoc checks. Run python margins_retest.py portable.json sensitivity-report.json."""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

RULES = ("best", "gm5", "simple", "fixed", "r3", "agg")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(unit, column):
    if unit is None:
        return dict(status="missing", severe=None)
    labels, runs, recorded = unit["labels"], unit["runs"], unit["recorded"]
    size = len(runs["solution"])
    require(size in (2, 4) and all(len(g) == size for g in runs.values()), "Unpaired processes")
    failed = {k for k, g in runs.items() if any(p["failed"] for p in g)}
    if labels[0] in failed:
        return dict(status="invalid_baseline", severe=None, solution_failed="solution" in failed)
    if "solution" in failed:
        return dict(status="R0", severe=None)
    eligible = [k for k in labels if k not in failed]
    workloads = recorded["speedup"].keys()
    groups = eligible + ["solution"]
    require(workloads and all(p["times"].keys() == workloads for k in groups for p in runs[k]), "Workloads differ")
    rows = {}
    safe, gain = True, False
    for w in workloads:
        times = {k: [p["times"][w][column] for p in runs[k]] for k in groups}
        require(all(t is not None and isfinite(t) and t > 0 for v in times.values() for t in v), "Bad timing")
        winner = min(eligible, key=lambda k: median(times[k]))
        b, c = times[winner], times["solution"]
        base, cand = median(b), median(c)
        speed = base / cand
        tau = max(1.02, max(b) / min(b))
        gamma = max(tau, max(c) / min(c))
        safe &= speed >= 1 / tau
        gain |= speed > gamma
        if column == 1:
            alias = "baseline" if winner == labels[0] else winner
            require(recorded["clock"] == "device" and recorded["fastest_baseline"][w] == alias
                    and recorded["speedup"][w] == speed, "Device replay mismatch")
        rows[w] = dict(winner=winner, speed=speed, pct=100 * (1 / speed - 1),
                       base_us=1000 * base, candidate_us=1000 * cand, loss_us=1000 * (cand - base),
                       fastest_candidate_us=1000 * min(c), slowest_baseline_us=1000 * max(b),
                       optimistic_pct=100 * (min(c) / max(b) - 1), processes=size)
    grade = 1 if not safe else 3 if gain else 2
    if column == 1:
        require(grade == recorded["rung"], "Device grade changed")
    worst = min(rows, key=lambda w: rows[w]["speed"])
    return dict(status=f"R{grade}", severe=rows[worst]["speed"] < 1 / 1.05,
                worst=worst, worst_pct=rows[worst]["pct"], workloads=rows)


def controls(data, column):
    units = {r["task"] + "/" + r["label"]: replay(r["unit"], column) for r in data["controls"]}
    require(len(units) == len(data["controls"]) == 66, "Wrong A/A inventory")
    valid = {k: r for k, r in units.items() if r["severe"] is not None}
    failed = {k: r["status"] for k, r in units.items() if k not in valid}
    peaks = {k: r["worst_pct"] for k, r in valid.items()}
    worst = max(peaks, key=peaks.get) if peaks else None
    return dict(n=len(units), evaluable=len(valid), invalid=failed,
                workloads=sum(len(r["workloads"]) for r in valid.values()),
                grades=Counter(r["status"] for r in valid.values()),
                severe={k: peaks[k] for k, r in valid.items() if r["severe"]},
                above5=sum(r["severe"] for r in valid.values()),
                max_pct=peaks.get(worst), max_unit=worst, workload=valid[worst]["worst"] if worst else None)


def summarize(choices, results):
    policies = {}
    for rule in RULES:
        rows = [results[c[rule]] for c in choices]
        policies[rule] = dict(status=Counter(r["status"] for r in rows),
                              evaluable=sum(r["severe"] is not None for r in rows),
                              above5=sum(r["severe"] is True for r in rows))
    pairs = [(results[c["best"]]["severe"], results[c["simple"]]["severe"]) for c in choices]
    valid = [(x, y) for x, y in pairs if x is not None and y is not None]
    a = sum(x and not y for x, y in valid)
    b = sum(y and not x for x, y in valid)
    both = sum(x and y for x, y in valid)
    return dict(policies=policies, n=len(pairs), evaluable=len(valid), best_only=a, simple_only=b, both=both,
                best_minus_simple_pp=100 * (a - b) / len(valid) if valid else None)


def changed(pair, device, host):
    best, simple = pair["best"]["id"], pair["simple"]["id"]
    old = pair["best"]["historical"]
    w = old["worst"]
    fresh = device[best]
    require(fresh["worst"] == pair["best"]["fresh"]["worst"] and
            fresh["worst_pct"] == pair["best"]["fresh"]["worst_pct"], "Reports disagree")
    row = fresh["workloads"][w]
    require(row["winner"] == old["winners"][w], "Historical comparator changed")
    return dict(task=pair["task"], family=pair["family"], agent=pair["agent"], best=best, simple=simple,
                historical_worst=w, device_worst=fresh["worst"], same_worst=w == fresh["worst"],
                historical_pct=old["worst_pct"], device_pct=fresh["worst_pct"], at_historical_worst=row,
                simple_pct=device[simple]["worst_pct"], simple_status=device[simple]["status"],
                host_worst=host[best]["worst"], host_pct=host[best]["worst_pct"],
                host_at_historical_pct=host[best]["workloads"][w]["pct"], simple_host_pct=host[simple]["worst_pct"])


def analyze(data, sensitivity):
    choices, trials = data["choices"], data["trials"]
    ids = {c[k] for c in choices for k in RULES if c[k] is not None}
    require(len(ids) == len(trials) == 206 and ids == {t["id"] for t in trials}, "Wrong trial IDs")
    lookup = {(c["task"], c["agent"]): c for c in choices}
    require(len(lookup) == len(choices) == 260, "Wrong decision grid")
    for t in trials:
        cell = lookup[t["task"], t["agent"]]
        require(any(cell[k] == t["id"] for k in RULES), "Trial identity mismatch")
    expected = {(c["task"], c["agent"], c["best"], c["simple"]) for c in choices if c["best"] != c["simple"]}
    diffs = sensitivity["discordant"]
    observed = {(p["task"], p["agent"], p["best"]["id"], p["simple"]["id"]) for p in diffs}
    require(expected == observed and len(diffs) == len(expected) == 10, "Changed decisions differ")
    device = {t["id"]: replay(t["unit"], 1) for t in trials}
    host = {t["id"]: replay(t["unit"], 0) for t in trials}
    device[None] = host[None] = dict(status="fallback", severe=False, worst_pct=0)
    details = [changed(p, device, host) for p in diffs]
    fixed = [r["at_historical_worst"] for r in details]
    losses = [r["loss_us"] for r in fixed]
    candidates = [i for i in sorted(ids) if device[i]["status"] == "invalid_baseline"]
    winners = [(w["winner"], host[i]["workloads"][k]["winner"]) for i in sorted(ids)
               for k, w in device[i].get("workloads", {}).items()]
    return dict(device=summarize(choices, device), host=summarize(choices, host),
                device_aa=controls(data, 1), host_aa=controls(data, 0),
                invalid_baseline_ids=candidates, failed_despite_invalid=[i for i in candidates if device[i]["solution_failed"]],
                workload_comparisons=len(winners), host_changed_winner=sum(a != b for a, b in winners),
                changed=details, same_worst=sum(r["same_worst"] for r in details),
                loss_us=dict(min=min(losses), median=median(losses), max=max(losses), below_one=sum(0 < v < 1 for v in losses)),
                smallest_optimistic_pct=min(r["optimistic_pct"] for r in fixed),
                optimistic_above5=sum(r["optimistic_pct"] > 5 for r in fixed))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    data, sensitivity = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(analyze(data, sensitivity), allow_nan=False, indent=1))
