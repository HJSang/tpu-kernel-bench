"""Supplement to analyze_fresh.py --replay. Run python paired_checks.py portable.json."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import fmean, quantiles
import sys

RULES = ("best", "gm5", "simple", "fixed", "r3", "agg")
NAMES = dict(zip("ABCDE", ("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek")))
FROZEN = "4921179e1f9e0bc5d1a9bb1074a4a058bc6a6cde532bf8cf2ef3366f155de391"
SEED, DRAWS = 20261220, 10000
ENDPOINTS = ("severe", "r0_or_severe", "r0_or_r1")
EXCLUDE = {"flash_attention_bwd", "flash_attention_fwd", "grouped_matmul_fwd", "kda_fwd_bwd",
           "moe_experts_deepseek_ep_shard", "moe_experts_qwen3moe", "mxfp4_linear_gptoss",
           "ragged_paged_attention", "rope_llama3"}
EXTRA = {"gdn_decode_conv_state", "lightning_indexer_fwd", "moe_router_topk_decode",
         "ragged_gather_reduce", "sparse_mla_fwd"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def outcome(unit):
    if unit is None:
        return dict(status="missing", severe=None)
    row = unit["recorded"]
    grade = row["rung"]
    if grade is None:
        return dict(status="invalid_baseline", severe=None)
    if grade == 0:
        return dict(status="R0", severe=None)
    s, tau, gamma = row["speedup"], row["noise_threshold"], row["faster_threshold"]
    check(s and s.keys() == tau.keys() == gamma.keys(), "Missing workload threshold")
    for w, value in s.items():
        check(value == row["fastest_baseline_ms"][w] / row["solution_ms"][w] > 0, "Wrong speedup")
        check(gamma[w] >= tau[w] >= 1.02, "Wrong thresholds")
    safe = all(s[w] >= 1 / tau[w] for w in s)
    gain = any(s[w] > gamma[w] for w in s)
    check(grade == (1 if not safe else 3 if gain else 2), "Wrong grade")
    worst = min(s.values())
    return dict(status=f"R{grade}", clock=row["clock"], severe=worst < 1 / 1.05,
                worst_pct=100 * (1 / worst - 1))


def events(record):
    status, severe = record["status"], record["severe"]
    if status == "R0":
        return None, True, True
    if severe is None:
        return None, None, None
    return severe, severe, status == "R1"


def per_task(rows):
    paired = [(x, y) for x, y, _ in rows if x is not None and y is not None]
    n, valid = len(rows), len(paired)
    a = sum(x and not y for x, y in paired)
    b = sum(y and not x for x, y in paired)
    both = sum(x and y for x, y in paired)
    lo = sum((x is True) - (y is not False) for x, y, same in rows if not same)
    hi = sum((x is not False) - (y is True) for x, y, same in rows if not same)
    return dict(n=n, valid=valid, best_only=a, simple_only=b, both=both,
                best=(a + both) / valid if valid else None, simple=(b + both) / valid if valid else None,
                diff=(a - b) / valid if valid else None, lower=lo / n, upper=hi / n)


def average(rows):
    valid = [r for r in rows if r["valid"]]
    count = sum(r["valid"] for r in rows)
    totals = {k: sum(r[k] for r in rows) for k in ("n", "best_only", "simple_only", "both")}
    rates = {k: fmean(r[k] for r in valid) if valid else None for k in ("best", "simple", "diff")}
    return dict(tasks=len(rows), evaluable_tasks=len(valid), evaluable=count, **totals, **rates,
                decision_diff=(totals["best_only"] - totals["simple_only"]) / count if count else None,
                bounds=[fmean(r[k] for r in rows) for k in ("lower", "upper")])


def interval(values):
    if len(values) < 2:
        return None
    cuts = quantiles(values, n=1000, method="inclusive")
    return [cuts[24], cuts[974]]


def report(cells, family, detail):
    tasks = {task: per_task(rows) for task, rows in cells.items()}
    groups = defaultdict(list)
    for task, row in tasks.items():
        groups[family[task]].append(row)
    blocks = {k: average(groups[k]) for k in sorted(groups)}
    summary = average(list(tasks.values()))
    rng = random.Random(SEED)
    draws, original, low, high = [], [], [], []
    population = list(blocks.values())
    for _ in range(DRAWS):
        sample = rng.choices(population, k=len(population))
        valid = [g for g in sample if g["evaluable_tasks"]]
        if valid:
            draws.append(fmean([g["diff"] for g in valid], weights=[g["evaluable_tasks"] for g in valid]))
            original.append(sum(g["best_only"] - g["simple_only"] for g in valid) / sum(g["evaluable"] for g in valid))
        for i, side in enumerate((low, high)):
            side.append(fmean([g["bounds"][i] for g in sample], weights=[g["tasks"] for g in sample]))
    summary.update(families=len(blocks), valid_draws=len(draws), descriptive95=interval(draws),
                   decision95=interval(original), zero_evaluable=sorted(t for t, r in tasks.items() if not r["valid"]))
    summary["bounds_envelope"] = [interval(low)[0], interval(high)[1]]
    if detail:
        summary["by_family"] = blocks
    return summary


def analyze(data):
    family, choices = data["family"], data["choices"]
    recovered = [dict(task=r["task"], agent=NAMES[r["agent"]], **{k: r[k] for k in RULES}) for r in choices]
    digest = sha256(json.dumps(recovered, indent=1).encode()).hexdigest()
    check(digest == FROZEN, "Choices differ from frozen plan")
    check(len(family) == 52 and len(set(family.values())) == 12, "Unexpected families")
    check(EXCLUDE | EXTRA <= family.keys(), "Missing sensitivity tasks")
    lookup = {t["id"]: t for t in data["trials"]}
    expected = {r[k] for r in choices for k in RULES if r[k] is not None}
    check(len(lookup) == len(data["trials"]) == 206 and lookup.keys() == expected, "Wrong trial inventory")
    results = {i: outcome(t["unit"]) for i, t in lookup.items()}
    results[None] = dict(status="fallback", severe=False, worst_pct=0)
    pairs, changes = [], []
    for row in choices:
        task, agent = row["task"], row["agent"]
        b, s = row["best"], row["simple"]
        for i in (b, s):
            if i is not None:
                check((lookup[i]["task"], lookup[i]["agent"]) == (task, agent), "Wrong candidate identity")
        pairs.append((task, b == s, events(results[b]), events(results[s])))
        if b != s:
            changes.append(dict(task=task, family=family[task], agent=agent,
                                best=dict(id=b, **results[b]), simple=dict(id=s, **results[s])))
    check(len(changes) == 10, "Expected ten changed decisions")
    subsets = dict(all=pairs, changed_only=[p for p in pairs if not p[1]],
                   retained43=[p for p in pairs if p[0] not in EXCLUDE],
                   retained38=[p for p in pairs if p[0] not in EXCLUDE | EXTRA])
    output = dict(direction="Best minus Simple", rates="fractions", bootstrap_seed=SEED, draws=DRAWS, changed=changes)
    for name, subset in subsets.items():
        output[name] = {}
        for j, endpoint in enumerate(ENDPOINTS):
            cells = defaultdict(list)
            for task, same, left, right in subset:
                cells[task].append((left[j], right[j], same))
            output[name][endpoint] = report(cells, family, name == "all")
    return output


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), allow_nan=False, separators=(",", ":")))
