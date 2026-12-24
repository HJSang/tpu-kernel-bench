"""Post hoc checks for selection, absolute latency losses and uncompiled routes."""

from collections import Counter
import json
from pathlib import Path
from statistics import geometric_mean, median
import sys

from oneshot import KEEP, paired, score
from dispatch_replay import AGENTS, observations, replay, require, select, signatures, summary


def impact(route, fresh):
    deltas = []
    for w, i in route.items():
        if i is None:
            deltas.append(0.)
        else:
            r = fresh[i]
            deltas.append(1000 * (r["solution_ms"][w] - r["fastest_baseline_ms"][w]))
    return max(0., *deltas)


def describe(losses):
    return dict(n=len(losses), median_us=median(losses), max_us=max(losses),
                above_us={str(t): sum(x > t for x in losses) for t in (0, 1, 5, 10, 100)})


def audit(data, rows, root):
    plans, scores = select(rows, data)
    fresh = observations(data, rows, scores)
    groups = Counter()
    discarded = Counter()
    for i, s in scores.items():
        if geometric_mean(s.values()) <= 1 or min(s.values()) >= 1 / 1.05:
            continue
        key = rows[i]["task"], AGENTS[rows[i]["agent"]]
        groups[key] += 1
        winner, = set(plans[key]["mean"].values())
        require(winner is not None, "A qualifying attempt must have a winner")
        if winner != i:
            discarded["another_loss" if min(scores[winner].values()) < 1 / 1.05 else "other"] += 1
    check = signatures(data, rows, root)["dispatch"]
    require(not check["conflicts"], "A shape selects multiple paths")
    keep = ("mean", "floor")
    losses = {k: [] for k in keep}
    mixed = []
    crossings = {"tested": Counter(), "other": Counter()}
    stable = {None: KEEP}
    pairs = []
    changed = []
    for (task, agent), p in plans.items():
        result = {k: replay(p[k], fresh) for k in (*keep, "dispatch")}
        if result["mean"]["gaps"] or result["floor"]["gaps"]:
            continue
        for k in keep:
            losses[k].append(impact(p[k], fresh))
        a, b = (next(iter(p[k].values())) for k in keep)
        pairs.append((a, b))
        for i in {a, b} - {None}:
            r = fresh[i]
            fields = ("speedup", "noise_threshold", "faster_threshold")
            s, tau, gamma = ([r[k][w] for w in scores[i]] for k in fields)
            stable[i] = score(s, tau, gamma, r["rung"]) if max(gamma) <= 1.02 else None
        if a != b:
            changed.append(dict(id=a, floor_id=b, floor_gm=result["floor"]["gm"],
                                floor_spread=max(fresh[b]["faster_threshold"].values()) if b is not None else None))
        if result["dispatch"]["mixed"]:
            flips = crossings["tested" if a != b else "other"]
            for w, old in scores[a].items():
                new = fresh[a]["speedup"][w]
                flips["selected" if old > 1 else "skipped"] += 1
                if old > 1 and new <= 1:
                    flips["to_tie" if new == 1 else "to_loss"] += 1
                if old <= 1 and new > 1:
                    flips["to_gain"] += 1
        if result["dispatch"]["mixed"] and p["mean"] == p["floor"]:
            mixed.append(dict(task=task, agent=agent, **result))
    require(len(mixed) == 28 and len(losses["mean"]) == 250, "Unexpected cohort")
    require(all(not m["dispatch"]["gaps"] for m in mixed), "Missing timing in replay")
    return dict(crossings=crossings, stable_pairs=paired(pairs, stable), changed=changed,
                attempt_losses=sum(groups.values()), affected_groups=len(groups),
                group_sizes=Counter(groups.values()), displaced=discarded,
                max_positive_latency_increase={k: describe(v) for k, v in losses.items()},
                signature_check=check, uncompiled_rows=mixed,
                uncompiled={k: summary([m[k] for m in mixed]) for k in ("mean", "dispatch")})


if __name__ == "__main__":
    _, portable, trials, root = sys.argv
    data, rows = (json.loads(Path(p).read_text()) for p in (portable, trials))
    print(json.dumps(audit(data, rows, Path(root)), indent=2, allow_nan=False))
