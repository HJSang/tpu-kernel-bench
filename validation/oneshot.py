"""python oneshot.py portable.json trials.json

Historical one-shot counts each attempt separately. Only the frozen retest subset has new
measurements. A fallback keeps unit speedup. A missing or invalid retest is never a fallback.
"""
from collections import Counter, defaultdict, namedtuple
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean as gm
import sys

AGENTS = dict(zip(("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek"), "ABCDE"))
Score = namedtuple("Score", "gm worst original symmetric fast2")
KEEP = Score(1., 1., "keep", "keep", False)


def require(ok):
    if not ok:
        raise ValueError("Inconsistent one-shot or retest records")


def score(s, tau, gamma, grade):
    triples = list(zip(s, tau, gamma, strict=True))
    require(triples and all(isfinite(x) and x > 0 and isfinite(g) and g >= t >= 1.02 for x, t, g in triples))
    gain = any(x > g for x, _, g in triples)

    def replay(limit):
        return 1 if any(x < 1 / t for x, t in zip(s, limit)) else 3 if gain else 2

    require(replay(tau) == grade)
    return Score(gm(s), min(s), f"R{grade}", f"R{replay(gamma)}",
                 grade == 3 and any(x > max(2., g) for x, _, g in triples))


def summary(rows):
    picks = [r for r in rows if r != KEEP]
    return dict(n=len(rows), selected=len(picks), above5=sum(r.worst < 1 / 1.05 for r in rows),
                original=Counter(r.original for r in rows), symmetric=Counter(r.symmetric for r in rows),
                gm=gm(r.gm for r in rows) if rows else None, selected_gm=gm(r.gm for r in picks) if picks else None)


def coverage(ids, fresh):
    tested = ids & fresh.keys()
    valid = sorted(i for i in tested if fresh[i] is not None)
    return dict(selected=len(ids), untested=len(ids - tested), invalid=len(tested) - len(valid),
                valid_ids=valid, valid=summary([fresh[i] for i in valid]))


def fast2(rows, old, agent):
    ids = [i for i, r in enumerate(rows) if r["agent"] == agent]
    wins = [old[i] for i in ids if rows[i]["grade"] == 3]
    n = sum(r.fast2 for r in wins)
    return dict(above2=n, attempts=len(ids), r3=len(wins), per_attempt=n / len(ids), per_r3=n / len(wins) if wins else None)


def paired(pairs, fresh):
    valid = [(a, b) for a, b in pairs if fresh[a] is not None and fresh[b] is not None]
    return dict(n=len(pairs), evaluable=len(valid), changed=sum(a != b for a, b in valid),
                picks={k: sum(pair[j] is not None for pair in pairs) for j, k in enumerate(("mean", "floor"))},
                mean=summary([fresh[a] for a, _ in valid]), floor=summary([fresh[b] for _, b in valid]))


def analyze(data, rows):
    old, fresh, cells = {}, {}, defaultdict(list)
    for i, r in enumerate(rows):
        cells[r["task"], AGENTS[r["agent"]]].append(i)
        require(r["grade"] in (-1, 0, 1, 2, 3))
        if r["grade"] >= 1:
            old[i] = score(r["ratio"], r["tau"], r["gamma"], r["grade"])
    require(len(rows) == 780 and len(old) == 623 and len(cells) == 260)
    for t in data["trials"]:
        i, r = t["id"], t["unit"]["recorded"]
        require(i in old and i in cells[t["task"], t["agent"]] and rows[i]["round"] == t["round"])
        fresh[i] = None
        if r["rung"] is not None:
            names = rows[i]["workload"]
            fields = ("speedup", "noise_threshold", "faster_threshold")
            require(all(r[k].keys() == set(names) for k in fields) and len(set(names)) == len(names))
            s, tau, gamma = ([r[k][w] for w in names] for k in fields)
            fresh[i] = score(s, tau, gamma, r["rung"])
    require(len(fresh) == len(data["trials"]) == 206 and sum(v is not None for v in fresh.values()) == 196)
    mean = {i for i in old if old[i].gm > 1}
    floor = {i for i in mean if old[i].worst >= .95}
    single = {}
    for rule, ids in (("mean", mean), ("floor", floor), ("mean_only", mean - floor)):
        picked = [old[i] for i in sorted(ids)]
        single[rule] = dict(historical=summary(picked), retested=coverage(ids, fresh))
        if rule != "mean_only":
            single[rule]["with_fallback"] = summary(picked + [KEEP] * (len(rows) - len(ids)))
    fresh[None] = KEEP
    groups = defaultdict(list)
    require(len(data["choices"]) == len(cells))

    def rank(i):
        return old[i].gm, -rows[i]["round"]

    for c in data["choices"]:
        ids = cells.pop((c["task"], c["agent"]))
        require(sorted(rows[i]["round"] for i in ids) == [1, 2, 3])
        pair = c["best"], c["simple"]
        require(pair == tuple(max(pool.intersection(ids), key=rank, default=None) for pool in (mean, floor)))
        groups["all"].append(pair)
        if all(rows[i]["grade"] != -1 for i in ids):
            groups["all_files"].append(pair)
        if c["agent"] != AGENTS["pi-deepseek"]:
            groups["without_deepseek"].append(pair)
    return dict(oneshot=single, fast2={agent: fast2(rows, old, agent) for agent in AGENTS},
                best_of_three={name: paired(pairs, fresh) for name, pairs in groups.items()})


if __name__ == "__main__":
    portable, historical = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(analyze(portable, historical), indent=2, allow_nan=False))
