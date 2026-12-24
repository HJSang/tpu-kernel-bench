"""Synthetic call mixes for frozen choices. Run python phase_cost.py portable.json.
One prefill call and d decode calls represent workload invocations, not tokens or service traffic.
"""

import json
from math import copysign, isclose, isfinite, sqrt
from pathlib import Path
from statistics import geometric_mean
import sys

if Path(__file__).with_name("analyze_fresh.py").is_file():
    from analyze_fresh import ALIASES, inspect, read, require
else:
    from validation.analyze_fresh import ALIASES, inspect, read, require

# The 15 primary tasks in paper/figures/phases.py with exactly one timed label per phase.
TASKS = {
    "add_rmsnorm", "gelu_tanh_and_mul", "gemma3_sandwich_norm", "moe_experts_deepseek_ep_shard",
    "moe_layer_gptoss", "qkv_proj_qknorm_rope", "rmsnorm_eps1e-5", "rmsnorm_one_plus_w_qwen35",
    "rope_llama3", "rope_partial_qwen35", "rope_yarn_gptoss", "rope_yarn_interleaved_deepseek",
    "router_sigmoid_grouped_topk", "router_topk_softmax_gptoss", "scaled_embedding_gemma3",
}
CALLS = (1, 16, 64, 128, 256, 512, 1024)


def measurements(choice, policy, trials, workloads):
    i = choice[policy]
    if i is None:
        return (1, 1, 1, 1)  # Keeping the baseline has relative cost one at every mix.
    row = trials[i]
    task = row["task"]
    require((task, row["agent"]) == (choice["task"], choice["agent"]), "Mismatched selection")
    grade, result = inspect(row, [], {})
    require(grade in ("R1", "R2", "R3") and result["clock"] == "device", "Need valid device medians")
    cand, base = result["solution_ms"], result["fastest_baseline_ms"]
    names = [w for phase in ("prefill", "decode") for w in cand if phase in w]
    require(len(names) == 2 and len(set(names)) == 2 and set(names) == cand.keys() == base.keys()
            and "prefill" in names[0] and "decode" in names[1], "Unexpected phase labels")
    require(workloads.setdefault(task, names) == names, "Workload mismatch across trials")
    values = tuple(times[w] for times in (cand, base) for w in names)
    require(all(isfinite(v) and v > 0 for v in values), "Bad phase latency")
    return values


def cost(times, d):
    p, q, b, c = times
    return (p + d*q) / (b + d*c)


def crossings(mean, floor):
    # Cross-multiply the ratios because each candidate has its own baseline measurements.
    p, q, b, c = mean
    u, v, f, g = floor
    a, k, h = q*g - v*c, p*g + q*f - u*c - v*b, p*f - u*b
    if not a:
        roots = [-h / k] if k else []
        if not k and not h:
            return "all"
    else:
        delta = k*k - 4*a*h
        if delta < 0:
            return []
        z = -0.5 * (k + copysign(sqrt(delta), k))
        roots = [z/a, h/z] if delta else [-k/(2*a)]
    out = sorted(x for x in roots if x >= 0)
    require(all(isclose(cost(mean, x), cost(floor, x), rel_tol=1e-10) for x in out), "Bad crossing")
    return out


def summarize(rows):
    out = {}
    for d in CALLS:
        pairs = [(r["mean"][d], r["floor"][d]) for r in rows]
        m, f = (geometric_mean(side) for side in zip(*pairs))
        out[d] = dict(mean=m, floor=f, floor_over_mean=f/m, mean_lower=sum(x < y for x, y in pairs),
                      floor_lower=sum(y < x for x, y in pairs), tied=sum(x == y for x, y in pairs))
    return dict(n=len(rows), costs=out)


def analyze(data):
    trials = {r["id"]: r for r in data["trials"]}
    choices = data["choices"]
    require(len(trials) == len(data["trials"]) == 206 and len(choices) == 260, "Incomplete retest")
    require(sum(r["best"] != r["simple"] for r in choices) == 10, "Changed policy contrast")
    workloads, rows, changed = {}, [], []
    for r in choices:
        if r["task"] not in TASKS:
            continue
        m, f = (measurements(r, key, trials, workloads) for key in ("best", "simple"))
        row = dict(task=r["task"], agent=r["agent"], mean_id=r["best"], floor_id=r["simple"],
                   mean={d: cost(m, d) for d in CALLS}, floor={d: cost(f, d) for d in CALLS})
        rows.append(row)
        if r["best"] != r["simple"]:
            changed.append(dict(row, break_even_decode_calls=crossings(m, f)))
    grid = {(task, agent) for task in TASKS for agent in ALIASES.values()}
    require(len(rows) == len(grid) and {(r["task"], r["agent"]) for r in rows} == grid, "Incomplete grid")
    require(workloads.keys() == TASKS and len(changed) == 4, "Unexpected phase coverage")
    return dict(phase_order=["prefill", "decode"], workloads=workloads, all=summarize(rows),
                changed=summarize(changed), changed_rows=changed)


if __name__ == "__main__":
    print(json.dumps(analyze(read(Path(sys.argv[1]))), indent=2, allow_nan=False))
