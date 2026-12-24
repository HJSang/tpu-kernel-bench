"""Post hoc checks. Run python policy_cost.py portable.json trials.json medians.json [sweep.json]."""
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median
import sys

AGENTS = ("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek")
ALIASES = dict(zip(AGENTS, "ABCDE"))
FLOORS = (.85, .875, .90, .925, .95, 1 / 1.05, .975, .99, 1.0)
PERCENT = (1, 2, 3, 5, 10, 15, 20, 25, 30)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def history(rows, medians):
    cells, scores = defaultdict(list), {}
    for i, row in enumerate(rows):
        cells[row["task"], ALIASES[row["agent"]]].append(i)
        if row["grade"] < 1:
            continue
        groups = medians[str(i)]
        clock = {"host": 0, "device": 1}[row["clock"]]
        ratios = []
        for j, source in enumerate(row["source"]):
            times = {k: median(p[j][clock] for p in runs) for k, runs in groups.items()}
            require(all(isfinite(x) and x > 0 for x in times.values()), "Invalid historical time")
            require(times[source] == min(v for k, v in times.items() if k != "solution"), "Wrong comparator")
            ratios.append(times[source] / times["solution"])
        require(ratios == row["ratio"] and len(ratios) == len(row["workload"]), "Historical ratio mismatch")
        scores[i] = geometric_mean(ratios), min(ratios)
    require(len(rows) == 780 and len(cells) == 260 and len(scores) == len(medians) == 623, "Bad archive")
    for ids in cells.values():
        require(sorted(rows[i]["round"] for i in ids) == [1, 2, 3], "Wrong attempt budget")
    return cells, scores


def choose(cells, scores, rows, floor):
    result = {}
    for cell, ids in cells.items():
        eligible = [i for i in ids if i in scores and scores[i][0] > 1 and scores[i][1] >= floor]
        result[cell] = max(eligible, key=lambda i: (scores[i][0], -rows[i]["round"]), default=None)
    return result


def measure(trial, old):
    require((trial["task"], trial["agent"], trial["round"]) ==
            (old["task"], ALIASES[old["agent"]], old["round"]), "Trial identity mismatch")
    if trial["unit"] is None:
        return dict(status="missing")
    row = trial["unit"]["recorded"]
    grade = row["rung"]
    if grade is None:
        return dict(status="invalid_baseline")
    if grade == 0:
        return dict(status="R0")
    speed, b, c = row["speedup"], row["fastest_baseline_ms"], row["solution_ms"]
    require(speed.keys() == b.keys() == c.keys() == set(old["workload"]), "Workloads changed")
    require(all(speed[w] == b[w] / c[w] > 0 for w in speed), "Fresh ratio mismatch")
    values = [(s, 1000 * (c[w] - b[w])) for w, s in speed.items()]
    return dict(status=f"R{grade}", gm=geometric_mean(speed.values()), values=values)


def summarize(records):
    valid = [r for r in records if "gm" in r]
    counts = Counter(r["status"] for r in records)
    worst = [min(s for s, _ in r["values"]) for r in valid]
    severe = sum(s < 1 / 1.05 for s in worst)
    return dict(n=len(records), selected=len(records) - counts["keep"], keep=counts["keep"],
                evaluable=len(valid), untested=counts["untested"], missing=counts["missing"],
                invalid=counts["invalid_baseline"], r0=counts["R0"], r1=counts["R1"],
                r2=counts["R2"], r3=counts["R3"], above5=severe, at_most5=len(valid) - severe,
                gm=geometric_mean(r["gm"] for r in valid) if valid else None,
                worst_pct=100 * (1 / min(worst) - 1) if worst else None)


def events(pairs, predicate):
    x = [any(predicate(s, us) for s, us in left["values"]) for left, _ in pairs]
    y = [any(predicate(s, us) for s, us in right["values"]) for _, right in pairs]
    both = sum(a and b for a, b in zip(x, y))
    return dict(left=sum(x), right=sum(y), both=both,
                difference_pp=100 * (sum(x) - sum(y)) / len(pairs) if pairs else None)


def compare(left, right, measured, scan=False):
    require(left.keys() == right.keys(), "Different decision sets")
    pairs = [(measured[left[k]], measured[right[k]]) for k in left]
    known = [(a, b) for a, b in pairs if "gm" in a and "gm" in b]
    changed = [k for k in left if left[k] != right[k]]
    matched = [summarize([pair[j] for pair in known]) for j in (0, 1)]
    result = dict(n=len(left), paired=len(known), changed=len(changed),
                  new_keep=sum(right[k] is None for k in changed),
                  new_pick=sum(left[k] is None for k in changed),
                  substitutions=sum(left[k] is not None and right[k] is not None for k in changed),
                  left=summarize([a for a, _ in pairs]), right=summarize([b for _, b in pairs]),
                  paired_gm=[r["gm"] for r in matched], paired_r3=[r["r3"] for r in matched],
                  severe=events(known, lambda s, us: s < 1 / 1.05))
    if scan:
        result["loss_above_pct"] = {p: events(known, lambda s, us: s < 1 / (1 + p / 100)) for p in PERCENT}
        result["loss_at_least_us"] = {m: events(known, lambda s, us: us >= m) for m in (1, 5)}
        result["above5_and_at_least_us"] = {m: events(known, lambda s, us: s < 1 / 1.05 and us >= m)
                                            for m in (1, 5)}
    return result


def replay(unit, old, reference):
    labels, runs = unit["labels"], unit["runs"]
    require(labels == reference["labels"] and labels[0] == "baseline", "Changed sweep comparators")
    require(set(runs) == set(labels + ["solution"]), "Missing sweep implementation")
    n = len(runs["solution"])
    require(n in (2, 4) and all(len(g) == n for g in runs.values()), "Unpaired sweep processes")
    workloads = set(old["workload"])
    for group in runs.values():
        for p in group:
            require(type(p["failed"]) is bool and p["times"].keys() <= workloads, "Bad sweep process")
            require(p["failed"] or p["times"].keys() == workloads, "Incomplete sweep timings")
            for host, device, width in p["times"].values():
                require(isfinite(host) and host > 0 and width in (None, 1, 30), "Bad sweep host timing")
                require(device is None or isfinite(device) and device > 0, "Bad sweep device timing")
    failed = {k for k, group in runs.items() if any(p["failed"] for p in group)}
    if "baseline" in failed:
        return dict(rung=None, clock=None)
    eligible = [k for k in labels if k not in failed]
    names = eligible + ["solution"]
    on_device = all(v[1] is not None for k in names for p in runs[k] for v in p["times"].values())
    result = dict(clock="device" if on_device else "host", rung=0, fastest_baseline={}, fastest_baseline_ms={})
    speed, tau, gamma, candidate = {}, {}, {}, {}
    for w in old["workload"]:
        times = {k: [p["times"][w][int(on_device)] for p in runs[k]] for k in names if k not in failed}
        winner = min(eligible, key=lambda k: median(times[k]))
        b = times[winner]
        result["fastest_baseline"][w] = winner
        result["fastest_baseline_ms"][w] = median(b)
        if "solution" not in failed:
            c = times["solution"]
            candidate[w] = median(c)
            speed[w] = median(b) / candidate[w]
            tau[w] = max(1.02, max(b) / min(b))
            gamma[w] = max(tau[w], max(c) / min(c))
    if "solution" in failed:
        return result
    safe = all(speed[w] >= 1 / tau[w] for w in speed)
    gains = [speed[w] > gamma[w] for w in speed]
    result.update(solution_ms=candidate, speedup=speed, noise_threshold=tau, faster_threshold=gamma,
                  rung=1 if not safe else 3 if any(gains) else 2)
    if result["rung"] == 3:
        result["faster_on_every_workload"] = all(gains)
    return result


def extension(sweep, scans, frozen, rows, trials):
    expected = {i for f in (.99, 1.0) for i in scans[f].values() if i is not None and i not in frozen}
    require(expected == {126, 306, 366, 441, 451, 456, 503, 529, 543, 588, 604, 619, 713, 728},
            "Historical sweep IDs changed")
    require(isinstance(sweep, list) and len(sweep) == 14, "Expected fourteen sweep records")
    require(all(type(t["id"]) is int and type(t["round"]) is int for t in sweep), "Bad sweep index")
    require({t["id"] for t in sweep} == expected, "Sweep IDs differ from historical gaps")
    by_task = {t["task"]: t["unit"] for t in trials if t["unit"] is not None}
    extra, audit = {}, []
    for t in sorted(sweep, key=lambda item: item["id"]):
        i, unit = t["id"], t["unit"]
        if unit is not None:
            computed = replay(unit, rows[i], by_task[rows[i]["task"]])
            require(computed == unit["recorded"], f"Sweep replay mismatch at trial {i}")
        extra[i] = measure(t, rows[i])
        audit.append(dict(id=i, task=t["task"], agent=t["agent"], round=t["round"],
                          status=extra[i]["status"], clock=unit["recorded"]["clock"] if unit else None))
    return extra, audit


def analyze(data, rows, medians, sweep=None):
    cells, scores = history(rows, medians)
    mean = choose(cells, scores, rows, 0)
    floor = choose(cells, scores, rows, .95)
    choices = data["choices"]
    original = {(c["task"], c["agent"]): (c["best"], c["simple"]) for c in choices}
    require(len(choices) == 260 and original == {k: (mean[k], floor[k]) for k in cells}, "Frozen choices changed")
    ranked = sorted((i for i in mean.values() if i is not None), key=lambda i: (-scores[i][0], i))
    quota = sum(i is not None for i in floor.values())
    require(len(ranked) == 195 and quota == 188, "Unexpected replacement counts")
    retained = set(ranked[:quota])
    top = {k: i if i in retained else None for k, i in mean.items()}
    scans = {f: choose(cells, scores, rows, f) for f in FLOORS}
    frozen = {c[k] for c in choices for k in ("best", "gm5", "simple", "fixed", "r3", "agg") if c[k] is not None}
    trials = data["trials"]
    require(len(frozen) == len(trials) == 206 and frozen == {t["id"] for t in trials}, "Bad retest inventory")
    measured = {i: dict(status="untested") for i in scores}
    for trial in trials:
        i = trial["id"]
        require(i in scores, "Retested historical failure")
        measured[i] = measure(trial, rows[i])
    measured[None] = dict(status="keep", gm=1.0, values=[(1.0, 0.0)])
    report = dict(primary=compare(mean, floor, measured, scan=True), agents={}, floors=[])
    for agent, alias in ALIASES.items():
        keys = [k for k in cells if k[1] == alias]
        require(len(keys) == 52, "Incomplete agent stratum")
        report["agents"][agent] = compare({k: mean[k] for k in keys}, {k: floor[k] for k in keys}, measured, scan=True)
    extra = {}
    if sweep is not None:
        extra, audit = extension(sweep, scans, frozen, rows, trials)
        report["sweep_extension"] = dict(original=len(frozen), additional=len(extra), trials=audit)
    scan_results = {**measured, **extra}
    for f, picks in scans.items():
        untested = sorted(i for i in picks.values() if i is not None and scan_results[i]["status"] == "untested")
        report["floors"].append(dict(floor=f, allowed_loss_pct=100 * (1 / f - 1), untested_ids=untested,
                                     changed_from_floor=sum(picks[k] != floor[k] for k in cells),
                                     **compare(mean, picks, scan_results)))
        if extra:
            report["floors"][-1]["additional_ids"] = sorted(i for i in picks.values() if i in extra)
    report["top188_vs_floor"] = dict(dropped_ids=ranked[quota:], last_in_gm=scores[ranked[quota - 1]][0],
                                     first_out_gm=scores[ranked[quota]][0], **compare(top, floor, measured))
    return report


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    inputs = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    require(len(inputs) == 3 or isinstance(inputs[3], list), "Expected sweep.json to be a list")
    print(json.dumps(analyze(*inputs), allow_nan=False, separators=(",", ":")))
