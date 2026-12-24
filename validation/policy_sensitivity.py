"""Describe the frozen Best and Simple decisions. No tests or policy refitting.

Run python policy_sensitivity.py portable.json trials.json alongside analyze_fresh.py.
All rates and paired differences are fractions. Worst latency change is in percent.
"""

import json
from pathlib import Path
from statistics import geometric_mean
import sys

if __package__:
    from . import analyze_fresh as fresh
else:
    import analyze_fresh as fresh


def historical_choices(rows, choices):
    cells = {}
    for i, row in enumerate(rows):
        cell = row["task"], fresh.ALIASES[row["agent"]]
        cells.setdefault(cell, []).append(i)
    fresh.require(len(rows) == 780 and len(cells) == 260, "Incomplete historical trials")
    for c in choices:
        ids = cells[c["task"], c["agent"]]
        fresh.require(sorted(rows[i]["round"] for i in ids) == [1, 2, 3], "Incorrect rounds")
        means = {i: geometric_mean(rows[i]["ratio"]) for i in ids if rows[i]["grade"] >= 1}
        for policy in ("best", "simple"):
            eligible = [i for i, g in means.items() if g > 1 and (policy == "best" or min(rows[i]["ratio"]) >= .95)]
            chosen = max(eligible, key=lambda i: (means[i], -rows[i]["round"]), default=None)
            fresh.require(c[policy] == chosen, "Historical choice mismatch")


def outcome(status, clock=None, ratios=None, sources=None):
    if status == "fallback":
        return dict(status=status, clock=None, gm=1., worst_pct=0., severe=False, below95=False, boundary=False)
    if not ratios:
        return dict(status=status, clock=clock, gm=None, worst_pct=None, severe=None, below95=None, boundary=None)
    worst = min(ratios, key=ratios.get)
    s = ratios[worst]
    return dict(status=status, clock=clock, gm=geometric_mean(ratios.values()), worst_pct=100 * (1/s - 1),
                worst=worst, severe=s < 1/1.05, below95=s < .95, boundary=.95 <= s < 1/1.05, winners=sources)


def candidate(trial, old, gaps, masks):
    fresh.require((old["task"], fresh.ALIASES[old["agent"]], old["round"]) ==
                  (trial["task"], trial["agent"], trial["round"]), "Trial identity changed")
    ratios = dict(zip(old["workload"], old["ratio"], strict=True))
    sources = dict(zip(old["workload"], old["source"], strict=True))
    before = outcome(f'R{old["grade"]}', old["clock"], ratios, sources)
    status, result = fresh.inspect(trial, gaps, masks)
    result = result or {}
    after = outcome(status, result.get("clock"), result.get("speedup"), result.get("fastest_baseline"))
    changes = None
    if after["gm"] is not None:
        winners = after["winners"]
        fresh.require(winners.keys() == sources.keys(), "Workload identity changed")
        changes = [w for w in sources if sources[w] != winners[w]]
    repeat = len(trial["unit"]["runs"]["solution"]) == 4 if trial["unit"] else None
    return dict(id=trial["id"], round=trial["round"], historical=before, fresh=after,
                fresh_repeat=repeat, changed_winners=changes)


def classify(pair):
    selected = [pair[k] for k in ("best", "simple") if pair[k]["id"] is not None]
    if not selected:
        return "both_fallback"
    if any(p["fresh"]["gm"] is None for p in selected):
        return "unresolved"
    return "host" if any(p["fresh"]["clock"] == "host" for p in selected) else "device"


def summarize(pairs, period="fresh"):
    if not pairs:
        return dict(n=0)
    rows = [(p["best"][period], p["simple"][period], p["action"] == "same") for p in pairs]
    known = [(b, s) for b, s, _ in rows if b["gm"] is not None and s["gm"] is not None]
    counts = {key: fresh.contrast([(b[key], s[key], same) for b, s, same in rows]) for key in ("severe", "below95")}
    gains = {}
    for j, name in enumerate(("best", "simple")):
        values = [pair[j] for pair in known]
        gains[name] = dict(gm=geometric_mean(v["gm"] for v in values) if values else None,
                           gm_above_one=sum(v["gm"] > 1 for v in values), r3=sum(v["status"] == "R3" for v in values),
                           boundary=sum(v["boundary"] for v in values))
    ratio = gains["simple"]["gm"] / gains["best"]["gm"] if known else None
    return dict(n=len(rows), paired=len(known), gains=gains, simple_over_best_gm=ratio, **counts)


def analyze(data, rows):
    choices, family = data["choices"], data["family"]
    fresh.analyze(data)
    historical_choices(rows, choices)
    gaps, masks = [], {}
    selected = {t["id"]: candidate(t, rows[t["id"]], gaps, masks) for t in data["trials"]}
    selected[None] = dict(id=None, round=None, historical=outcome("fallback"), fresh=outcome("fallback"),
                          fresh_repeat=None, changed_winners=None)
    pairs = []
    for c in choices:
        b, s = c["best"], c["simple"]
        action = "same" if b == s else "fallback" if s is None else "alternative"
        pair = dict(task=c["task"], family=family[c["task"]], agent=c["agent"], action=action,
                    best=selected[b], simple=selected[s])
        pair["fresh_clock"] = classify(pair)
        pairs.append(pair)
    changed = [p for p in pairs if p["action"] != "same"]
    fresh.require(len(changed) == 10, "Unexpected discordant population")
    available = [p for p in selected.values() if p["changed_winners"] is not None]
    agreement = dict(evaluable_trials=len(available), changed_trials=sum(bool(p["changed_winners"]) for p in available),
                     workload_pairs=sum(len(p["historical"]["winners"]) for p in available),
                     changed_workloads=sum(len(p["changed_winners"]) for p in available))
    slices = dict(all=pairs, discordant=changed)
    for key in ("fallback", "alternative"):
        slices[key] = [p for p in changed if p["action"] == key]
    for clock in ("device", "host", "both_fallback", "unresolved"):
        slices[clock] = [p for p in pairs if p["fresh_clock"] == clock]
        slices["discordant_" + clock] = [p for p in changed if p["fresh_clock"] == clock]
    slices["device_or_fallback"] = [p for p in pairs if p["fresh_clock"] in ("device", "both_fallback")]
    for label, repeat in (("one_block", False), ("repeated", True)):
        slices[label] = [p for p in pairs if p["best"]["fresh_repeat"] is repeat]
        slices["discordant_" + label] = [p for p in changed if p["best"]["fresh_repeat"] is repeat]
    boundary = {period: [i for i, p in selected.items() if p[period]["boundary"]] for period in ("historical", "fresh")}
    return dict(discordant=changed, winners=agreement, boundary_ids=boundary,
                changed_winner_ids=[p["id"] for p in available if p["changed_winners"]],
                historical={k: summarize(v, "historical") for k, v in slices.items()},
                fresh={k: summarize(v) for k, v in slices.items()},
                leave_out={f: summarize([p for p in pairs if p["family"] != f]) for f in sorted(set(family.values()))})


if __name__ == "__main__":
    portable, historical = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(json.dumps(analyze(portable, historical), indent=2, allow_nan=False))
