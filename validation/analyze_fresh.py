"""Analyze frozen choices with independent measurements. Uses only the Python standard library.

Private: python validation/analyze_fresh.py --choices choices.json --manifest selection.json --out RESULTS --export portable.json
Portable: python analyze_fresh.py --replay portable.json
Rerun without --export for progress. Errors and incomplete measurements are distinct from baseline fallback.
"""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import median, quantiles

RULES = ("best", "gm5", "simple", "fixed", "r3", "agg")
AGENTS = ("codex-astra", "claude-fable", "claude-opus", "pi-kimi", "pi-deepseek")
ALIASES = dict(zip(AGENTS, "ABCDE"))
EXCLUDE = {"flash_attention_bwd", "flash_attention_fwd", "grouped_matmul_fwd", "kda_fwd_bwd",
           "moe_experts_deepseek_ep_shard", "moe_experts_qwen3moe", "mxfp4_linear_gptoss",
           "ragged_paged_attention", "rope_llama3"}
NONPLAIN = {"gdn_decode_conv_state", "lightning_indexer_fwd", "moe_router_topk_decode",
            "ragged_gather_reduce", "sparse_mla_fwd"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def families(repo):
    tree = ast.parse((repo / "paper/figures/robustness.py").read_text())
    groups, = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(x, ast.Name) and x.id == "FAMILIES" for x in n.targets)]
    return {t: name for name, names in groups.items() for t in names.split()}


def process(raw, spec):
    entries = raw["workloads"]
    require(entries.keys() == spec.keys(), "Workload set changed")
    times = {}
    for w, timed in spec.items():
        item = entries[w]
        if not timed or not item.get("samples_ms"):
            require(not timed or item["error"], "Missing timed workload")
            continue
        host, device = item["samples_ms"], item.get("device_samples_ms", [])
        width = item.get("trace_block_size")
        require(len(host) == 30 and len(device) in (0, 30), "Incomplete sample group")
        require(all(math.isfinite(x) and x > 0 for x in host + device), "Bad latency")
        require(width in (1, 30, None) and item.get("complete_device_trace", bool(device)) == bool(device),
                "Inconsistent device profile")
        times[w] = [median(host), median(device) if device else None, width]
    masks = {w: [[int(v["masked"]), int(v["total"])] for v in e["reference_coverage"]]
             for w, e in entries.items() if "reference_coverage" in e}
    return dict(failed=any(bool(e["error"]) for e in entries.values()), times=times, masks=masks)


def calculate(labels, runs):
    failed = {name for name, group in runs.items() if any(p["failed"] for p in group)}
    if labels[0] in failed:
        return dict(rung=None, clock=None)
    eligible = [k for k in labels if k not in failed]
    groups = eligible + ["solution"]
    device = all(v[1] is not None for k in groups for p in runs[k] for v in p["times"].values())
    out = dict(clock="device" if device else "host", rung=0, fastest_baseline={}, fastest_baseline_ms={})
    ratios, tau, gamma, solution = {}, {}, {}, {}
    for w in runs[eligible[0]][0]["times"]:
        times = {k: [p["times"][w][int(device)] for p in runs[k]] for k in groups if k not in failed}
        winner = min(eligible, key=lambda k: median(times[k]))
        b = times[winner]
        out["fastest_baseline"][w] = "baseline" if winner == labels[0] else winner
        out["fastest_baseline_ms"][w] = median(b)
        if "solution" not in failed:
            c = times["solution"]
            solution[w] = median(c)
            ratios[w] = median(b) / median(c)
            tau[w] = max(1.02, max(b) / min(b))
            gamma[w] = max(tau[w], max(c) / min(c))
    if "solution" in failed:
        return out
    require(bool(ratios), "No timed workload")
    safe = all(ratios[w] >= 1 / tau[w] for w in ratios)
    gains = [ratios[w] > gamma[w] for w in ratios]
    out.update(solution_ms=solution, speedup=ratios, noise_threshold=tau, faster_threshold=gamma,
               rung=1 if not safe else 3 if any(gains) else 2)
    if out["rung"] == 3:
        out["faster_on_every_workload"] = all(gains)
    return out


def extract(folder, job, spec, seed):
    if not (folder / "score.json").exists():
        return None
    meta = read(folder / "meta.json")
    require(meta["job"] == job, f"Frozen manifest or code mismatch for {job['key']}")
    if "id" in job:
        require(digest(folder / "solution.py") == job["solution_sha256"], "Changed solution")
    labels = job["labels"]
    left = labels + ["solution"]
    sequence = [f"{k}{i}" for i in range(1, 5) for k in (left if i % 2 else reversed(left))]
    first = read(folder / (sequence[0] + ".json"))
    repeat = any(x < 0.01 for w in first["workloads"].values() for x in w.get("device_samples_ms", []))
    expected = sequence if repeat else sequence[:len(sequence) // 2]
    require([p["name"] for p in meta["order"]] == expected, "Invalid process schedule")
    runs = {name: [] for name in left}
    for name in expected:
        raw = read(folder / (name + ".json"))
        label = name[:-1]
        impl = labels[0] if label == "solution" and "id" not in job else label
        require(raw["seed"] == seed and raw["task"] == job["task"] and Path(raw["impl"]).stem == impl,
                "Mismatched process identity")
        runs[label].append(process(raw, spec))
    excluded = {k for k in labels if any(p["failed"] for p in runs[k])}
    require(excluded == set(meta["excluded"]), "Comparator exclusion mismatch")
    result = calculate(labels, runs)
    recorded = read(folder / "score.json")
    require(all(recorded[k] == v for k, v in result.items()), "Score replay mismatch")
    return dict(labels=labels, runs=runs, recorded=result)


def archive(args):
    root = args.repo
    require(digest(args.choices) == "4921179e1f9e0bc5d1a9bb1074a4a058bc6a6cde532bf8cf2ef3366f155de391"
            and digest(args.manifest) == "d7009f43621149b55ee7d8075b8905f1f50ec9b75ed93401dae5b82a8e81fae7",
            "Selection files differ from the frozen plan")
    family = families(root)
    seed = int((args.out / "seed").read_text())
    evaluator = {p.name: digest(p) for p in [root / "validation" / n for n in
                 ("scan_solution.py", "score_parallel.py", "score_fresh.py")] + [root / "tkb/harness.py", root / "tkb/score.py"]}
    manifest = read(args.manifest)
    controls, trials = [], []
    for task in sorted(family):
        dirs = [*root.glob(f"dataset/problems/L*/{task}"), root / "tasks" / task]
        directory = next(p for p in dirs if (p / "task.json").exists())
        spec = {w["id"]: w["timed"] for w in read(directory / "task.json")["workloads"]}
        files = {p.name: digest(p) for p in [directory / "task.json", *sorted(directory.glob("*.py"))]}
        labels = ["baseline"] + (["shipped"] if "shipped.py" in files else [])
        labels.extend(Path(k).stem for k in files if k.endswith("_xla.py"))
        common = dict(task=task, files=files, evaluator=evaluator)
        for label in labels:
            key = f"aa/{task}" if label == "baseline" else f"extra-aa/{task}/{label}"
            unit = extract(args.out / key, dict(common, key=key, labels=[label]), spec, seed)
            controls.append(dict(task=task, label=label, unit=unit))
        for row in manifest:
            if row["task"] != task:
                continue
            agent = ALIASES[row["agent"]]
            require(type(row["round"]) is int and row["round"] in (1, 2, 3), "Bad round")
            key = f'r{row["round"]}/{task}/{row["agent"]}'
            unit = extract(args.out / key, dict(common, key=key, labels=labels, **{k: row[k] for k in
                           ("agent", "round", "id", "solution_sha256")}), spec, seed)
            trials.append(dict(id=row["id"], task=task, agent=agent, round=row["round"], unit=unit))
    require(len(trials) == len(manifest) == 206, "Incomplete execution manifest")
    choices = [dict(task=r["task"], agent=ALIASES[r["agent"]], **{k: r[k] for k in RULES}) for r in read(args.choices)]
    return dict(family=family, choices=choices, trials=trials, controls=controls)


def inspect(row, gaps, masks):
    unit = row["unit"]
    if unit is None:
        return "missing", None
    labels, runs = unit["labels"], unit["runs"]
    require(set(runs) == set(labels + ["solution"]) and len({len(g) for g in runs.values()}) == 1
            and len(runs["solution"]) in (2, 4), "Incomplete processes")
    result = calculate(labels, runs)
    require(result == unit["recorded"], "Portable replay mismatch")
    for label, group in runs.items():
        for i, run in enumerate(group, 1):
            if run["masks"]:
                require(masks.setdefault(row["task"], run["masks"]) == run["masks"], "Reference coverage drift")
            for w, (_, device, width) in run["times"].items():
                if device is None and width is not None:
                    gaps.append(dict(task=row["task"], trial=row.get("id", row.get("label")),
                                     process=f"{label}{i}", workload=w, trace_block_size=width))
    grade = result["rung"]
    return ("invalid_baseline" if grade is None else f"R{grade}"), result


def decision(outcome):
    status, result = outcome
    if status == "fallback":
        return False, False
    if status == "R0":
        return None, True
    if result is None or status == "invalid_baseline":
        return None, None
    severe = min(result["speedup"].values()) < 1 / 1.05
    return severe, severe


def contrast(entries):
    paired = [(x, y) for x, y, _ in entries if None not in (x, y)]
    a = sum(x and not y for x, y in paired)
    b = sum(y and not x for x, y in paired)
    low = sum(0 if same else int(x or 0) - int(True if y is None else y) for x, y, same in entries)
    high = sum(0 if same else int(True if x is None else x) - int(y or 0) for x, y, same in entries)
    both = sum(x and y for x, y in paired)
    return dict(n=len(entries), changed=sum(not same for _, _, same in entries), evaluable=len(paired),
                best_only=a, simple_only=b, both=both, net=a-b, diff=(a-b)/len(paired) if paired else None,
                best_rate=(both+a)/len(paired) if paired else None, simple_rate=(both+b)/len(paired) if paired else None,
                lower=low, upper=high, all_bounds=[low/len(entries), high/len(entries)])


def paired(entries, family):
    grouped = defaultdict(list)
    for task, rows in entries.items():
        grouped[family[task]].extend(rows)
    families = {k: contrast(v) for k, v in sorted(grouped.items())}
    blocks, draws, limits = list(families.values()), [], []
    rng = random.Random(20261220)
    for _ in range(10000):
        sample = rng.choices(blocks, k=len(blocks))
        n = sum(v["evaluable"] for v in sample)
        if n:
            draws.append(sum(v["net"] for v in sample) / n)
        size = sum(v["n"] for v in sample)
        limits.append([sum(v[k] for v in sample) / size for k in ("lower", "upper")])
    cuts = quantiles(draws, n=1000, method="inclusive") if len(draws) > 1 else None
    return dict(overall=contrast([x for v in entries.values() for x in v]),
                tasks={k: contrast(v) for k, v in entries.items()}, families=families,
                draws=len(draws), descriptive95=[cuts[24], cuts[974]] if cuts else None,
                all_descriptive_envelope=[quantiles(side, n=1000, method="inclusive")[index]
                                          for side, index in zip(zip(*limits), (24, 974))])


def summarize(choices, results, family):
    policies = {k: Counter({s: 0 for s in ("fallback", "missing", "invalid_baseline", "R0", "R1", "R2", "R3",
                                        "severe", "unknown_severe", "adverse", "unknown_adverse")}) for k in RULES}
    endpoints = {name: defaultdict(list) for name in ("severe", "adverse")}
    for r in choices:
        values = {}
        for k in RULES:
            outcome = results[r[k]] if r[k] is not None else ("fallback", None)
            policies[k][outcome[0]] += 1
            values[k] = decision(outcome)
            for name, value in zip(endpoints, values[k]):
                policies[k][name] += value is True
                policies[k]["unknown_" + name] += value is None
        for j, groups in enumerate(endpoints.values()):
            groups[r["task"]].append((values["best"][j], values["simple"][j], r["best"] == r["simple"]))
    return dict(n=len(choices), policies=policies, best_minus_simple={name: paired(v, family) for name, v in endpoints.items()})


def analyze(data):
    family, choices, trials = data["family"], data["choices"], data["trials"]
    require(len(family) == 52 and len(set(family.values())) == 12, "Unexpected task families")
    require(len(choices) == 260 and {(r["task"], r["agent"]) for r in choices} ==
            set(product(family, ALIASES.values())), "Incomplete decision grid")
    lookup = {r["id"]: r for r in trials}
    require(len(lookup) == len(trials) == 206 and set(lookup) ==
            {r[k] for r in choices for k in RULES if r[k] is not None}, "Choice and trial IDs differ")
    gaps, masks = [], {}
    controls = {r["task"] + "/" + r["label"]: inspect(r, gaps, masks)[0] for r in data["controls"]}
    require(len(controls) == len(data["controls"]) == 66, "Incomplete control inventory")
    results = {i: inspect(r, gaps, masks) for i, r in lookup.items()}
    for r in choices:
        for k in RULES:
            i = r[k]
            if i is not None:
                require(all(lookup[i][f] == r[f] for f in ("task", "agent")), "Choice belongs to another cell")
    require(EXCLUDE | NONPLAIN <= family.keys(), "Changed sensitivity populations")
    restricted = {name: summarize([r for r in choices if r["task"] not in remove], results, family)
                  for name, remove in (("retained", EXCLUDE), ("retained_plain", EXCLUDE | NONPLAIN))}
    return dict(controls=controls, trials=Counter(s for s, _ in results.values()), incomplete_profiles=gaps,
                clocks=Counter(r["clock"] for _, r in results.values() if r and r["clock"]),
                masks=masks, restricted=restricted, **summarize(choices, results, family))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("choices", "manifest", "out", "export", "replay"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    if args.replay:
        if any((args.choices, args.manifest, args.out, args.export)):
            p.error("Use --replay alone")
        data = read(args.replay)
    else:
        if not all((args.choices, args.manifest, args.out)):
            p.error("Specify --choices, --manifest and --out")
        data = archive(args)
    report = analyze(data)
    if args.export:
        with args.export.open("x") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
