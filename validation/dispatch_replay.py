"""Post hoc arithmetic replay. Run python dispatch_replay.py portable.json trials.json [benchmark]."""
from collections import Counter, defaultdict
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean as gm
import sys

AGENTS = dict(zip(("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek"), "ABCDE"))
RULES = ("best", "gm5", "simple", "fixed", "r3", "agg")
PHASES = set("""add_rmsnorm gelu_tanh_and_mul gemma3_sandwich_norm moe_experts_deepseek_ep_shard
moe_layer_gptoss qkv_proj_qknorm_rope rmsnorm_eps1e-5 rmsnorm_one_plus_w_qwen35 rope_llama3
rope_partial_qwen35 rope_yarn_gptoss rope_yarn_interleaved_deepseek router_sigmoid_grouped_topk
router_topk_softmax_gptoss scaled_embedding_gemma3""".split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def select(rows, data):
    cells, names, scores = defaultdict(list), {}, {}
    for i, r in enumerate(rows):
        task = r["task"]
        cells[task, AGENTS[r["agent"]]].append(i)
        require(r["grade"] in (-1, 0, 1, 2, 3), "Unexpected grade")
        if r["grade"] < 1:
            continue
        w = r["workload"]
        require(w and sorted(set(w)) == w == names.setdefault(task, w), "Bad historical workload names")
        scores[i] = dict(zip(w, r["ratio"], strict=True))
        require(all(isfinite(s) and s > 0 for s in scores[i].values()), "Bad historical speedup")
    require(len(rows) == 780 and len(scores) == 623 and len(names) == 52, "Incomplete history")
    require(cells.keys() == set(product(data["family"], "ABCDE")) and len(data["choices"]) == 260, "Bad grid")
    plans = {}
    for c in data["choices"]:
        key = c["task"], c["agent"]
        ids, ws = cells[key], names[key[0]]
        require(key not in plans and sorted(rows[i]["round"] for i in ids) == [1, 2, 3], "Bad rounds")
        require(all(c[k] is None or type(c[k]) is int and c[k] in ids and c[k] in scores for k in RULES),
                "Out-of-cell selection")
        good = [i for i in ids if i in scores]
        def pick(values):
            return max((i for i in values if values[i] > 1),
                       key=lambda i: (values[i], -rows[i]["round"]), default=None)
        means = {i: gm(scores[i].values()) for i in good}
        m = pick(means)
        h = pick({i: means[i] for i in good if min(scores[i].values()) >= .95})
        require((m, h) == (c["best"], c["simple"]), "Frozen choice mismatch")
        plans[key] = dict(mean=dict.fromkeys(ws, m), floor=dict.fromkeys(ws, h),
                          dispatch={w: m if m is not None and scores[m][w] > 1 else None for w in ws},
                          across={w: pick({i: scores[i][w] for i in good}) for w in ws})
    return plans, scores


def observations(data, rows, scores):
    expected = {c[k] for c in data["choices"] for k in RULES if c[k] is not None}
    trials = data["trials"]
    require({t["id"] for t in trials} == expected and len(expected) == len(trials) == 206, "Bad inventory")
    fresh = {}
    for t in trials:
        i = t["id"]
        require(type(i) is int and (t["task"], t["agent"], t["round"]) ==
                (rows[i]["task"], AGENTS[rows[i]["agent"]], rows[i]["round"]), "Trial identity mismatch")
        r = fresh[i] = t["unit"]["recorded"]
        if r["rung"] is None:
            continue
        require(r["clock"] == "device" and r["rung"] in (1, 2, 3), "Unexpected retest state")
        fields = ("speedup", "noise_threshold", "faster_threshold", "solution_ms", "fastest_baseline_ms")
        require(all(r[k].keys() == scores[i].keys() for k in fields), "Retest workload mismatch")
        for w in scores[i]:
            s, tau, gamma, c, b = (r[k][w] for k in fields)
            require(all(isfinite(x) and x > 0 for x in (s, tau, gamma, c, b)) and
                    s == b / c and gamma >= tau >= 1.02, "Invalid retest ratio or threshold")
    return fresh


def replay(route, fresh):
    speeds, gaps = {}, {}
    regressed = gained = False
    for w, i in route.items():
        if i is None:
            speeds[w] = 1.0
        elif i not in fresh or fresh[i]["rung"] is None:
            gaps[w] = "untested" if i not in fresh else "invalid_baseline"
        else:
            r = fresh[i]
            s = speeds[w] = r["speedup"][w]
            regressed |= s < 1 / r["noise_threshold"][w]
            gained |= s > r["faster_threshold"][w]
    severe = any(s < 1 / 1.05 for s in speeds.values())
    used = set(route.values())
    if gaps or used == {None}:
        grade = "unknown" if gaps else "keep"
    else:
        grade = "R1" if regressed else "R3" if gained else "R2"
    return dict(route=route, speedup=speeds, gaps=gaps, grade=grade, mixed=len(used) > 1,
                gm=None if gaps else gm(speeds.values()), known_severe=severe, known_regression=regressed)


def summary(records):
    valid = [r for r in records if not r["gaps"]]
    counts = Counter(r["grade"] for r in records)
    lower = sum(r["known_severe"] for r in records)
    upper = lower + sum(not r["known_severe"] for r in records if r["gaps"])
    possible = sum(not r["known_regression"] for r in records if r["gaps"])
    routes = [i for r in records for i in r["route"].values()]
    gaps = Counter(reason for r in records for reason in r["gaps"].values())
    return dict(n=len(records), evaluable=len(valid), grades=counts, mixed=sum(r["mixed"] for r in records),
                gap_shapes=gaps, gap_decisions=sum(bool(r["gaps"]) for r in records),
                shapes=len(routes), baseline_shapes=routes.count(None), programs=len(set(routes) - {None}),
                severe=sum(r["known_severe"] for r in valid), severe_bounds=[lower, upper],
                r3=counts["R3"], r3_bounds=[counts["R3"], counts["R3"] + possible],
                gm=gm(r["gm"] for r in valid) if valid else None)


def phase_cost(record, base_id, fresh, d):
    if base_id is None:
        return 1.0
    r = fresh[base_id]
    b, c = r["fastest_baseline_ms"], r["solution_ms"]
    weights = {w: d if "decode" in w else 1 for w in b}
    require(len(b) == 2 and sorted(weights.values()) == [1, d] and all(("prefill" in w) != ("decode" in w) for w in b), "Bad phases")
    cost = sum(n * (b[w] if record["route"][w] is None else c[w]) for w, n in weights.items())
    return cost / sum(n * b[w] for w, n in weights.items())


def analyze(data, rows):
    plans, scores = select(rows, data)
    fresh = observations(data, rows, scores)
    require(sum(r["rung"] is None for r in fresh.values()) == 10, "Invalid comparator count changed")
    results = {k: {p: replay(v, fresh) for p, v in plan.items()} for k, plan in plans.items()}
    common = [k for k, r in results.items() if not r["mean"]["gaps"] and not r["floor"]["gaps"]]
    changed = [k for k, p in plans.items() if p["mean"] != p["floor"]]
    phases = [k for k in common if k[0] in PHASES]
    four = [k for k in phases if k in changed]
    covered = [k for k in common if not results[k]["across"]["gaps"]]
    require(len(common) == 250 and len(changed) == 10 and set(changed) <= set(common), "Bad common sample")
    require(len(phases) == 75 and len(four) == 4, "Bad phase sample")
    samples = dict(full=plans, common=common, changed=changed, phase=phases, phase_changed=four, covered=covered)
    reports = {}
    for name, keys in samples.items():
        reports[name] = {p: summary([results[k][p] for k in keys]) for p in ("mean", "floor", "dispatch", "across")}
        reports[name]["dispatch_only"] = summary([results[k]["dispatch"] for k in keys if results[k]["dispatch"]["mixed"]])
        if name in ("phase", "phase_changed"):
            for d in (16, 1024):
                def costs(p, k):
                    base = "mean" if p == "dispatch" else p
                    return phase_cost(results[k][p], next(iter(plans[k][base].values())), fresh, d)
                reports[name][f"latency_d{d}"] = {p: gm(costs(p, k) for k in keys) for p in ("mean", "floor", "dispatch")}
    missing = sorted({i for p in plans.values() for i in p["across"].values() if i is not None and i not in fresh})
    details = [dict(task=k[0], agent=k[1], **r) for k, r in results.items() if k in changed or r["across"]["gaps"]]
    return dict(scope="Historical routing over recorded ratios. No compiled dispatch, routing cost or joint correctness test.",
                samples=reports, untested_ids=missing, changed_or_unresolved=details)


def signatures(data, rows, root):
    tasks = {}
    for path in root.rglob("task.json"):
        task = json.loads(path.read_text())
        require(task["name"] not in tasks, "Duplicate task")
        tasks[task["name"]] = task
    plans, _ = select(rows, data)
    result = {}
    for policy in ("dispatch", "across"):
        mixed, conflicts = 0, []
        for (name, agent), plan in plans.items():
            route = plan[policy]
            if len(set(route.values())) < 2:
                continue
            mixed += 1
            spec = tasks[name]
            groups = defaultdict(set)
            for w in spec["workloads"]:
                if w["timed"]:
                    shape = tuple(str(w["axes"].get(a, a)) for x in spec["inputs"].values() for a in x["shape"])
                    groups[shape].add(route[w["id"]])
            if any(len(paths) > 1 for paths in groups.values()):
                conflicts.append([name, agent])
        result[policy] = dict(mixed=mixed, conflicts=conflicts)
    return result


if __name__ == "__main__":
    _, portable, trials, *benchmark = sys.argv
    data, rows = (json.loads(Path(p).read_text()) for p in (portable, trials))
    result = analyze(data, rows)
    if benchmark:
        root, = benchmark
        result["signature_check"] = signatures(data, rows, Path(root))
    print(json.dumps(result, allow_nan=False, indent=1))
