"""Audit the amended tasks separately. Keep analyze_fresh.py beside this script.

Private: --main portable.json --repo amended --manifest stress.json --out stress --calibration calibration --export stress-data.json
Public: --main portable.json --replay stress-data.json
"""

import argparse
import ast
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import geometric_mean

if __package__:
    from .analyze_fresh import ALIASES, EXCLUDE, analyze, digest, extract, inspect, read, require
else:
    from analyze_fresh import ALIASES, EXCLUDE, analyze, digest, extract, inspect, read, require

AMENDED = EXCLUDE - {"moe_experts_deepseek_ep_shard", "moe_experts_qwen3moe"}


def calibration(roots, platform, task, directory, spec, files):
    reports = [read(p) for root in roots if (p := root / task / "error-calibration.json").is_file()]
    matching = [r for r in reports if r["sha256"] == files]
    require(len(matching) == 1, f"Need one matching {platform} calibration for {task}")
    report, = matching
    require(report["task"] == task and report["platform"] == platform, "Calibration identity mismatch")
    cases = set(product(spec, range(4)))
    records = report["records"]
    require(len(records) == len(cases) and {(r["workload"], r["input_set"]) for r in records} == cases
            and all(r["impl"] == "baseline" for r in records), "Incomplete calibration cases")
    tree = ast.parse((directory / "mutants.py").read_text())
    names, = [{m.id for m in n.value.elts} for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "MUTANTS" for t in n.targets)]
    rejected = report["rejected"]
    require(names and names == rejected.keys(), "Missing negative control")
    for hits in rejected.values():
        require(all((w, i) in cases and not spec[w] for w, i in hits), "Bad negative control case")
    failures = [[r["workload"], r["input_set"]] for r in records if r.get("error")]
    passed = not failures and all(rejected.values())
    require(passed == report["passed"], "Inconsistent calibration result")
    return dict(cases=len(cases), failures=failures, rejected=rejected, passed=passed)


def export(args):
    require(digest(args.manifest) == "3479fb7b2997b37300851c75b4102a70b964764f09c1e91a6a5cceaf5d4ba641",
            "Unexpected stress manifest")
    manifest, root = read(args.manifest), args.repo
    seed = int((args.out / "seed").read_text())
    paths = ["validation/scan_solution.py", "validation/score_parallel.py", "validation/score_fresh.py",
             "tkb/harness.py", "tkb/score.py"]
    evaluator = {Path(k).name: digest(root / k) for k in paths}
    checks, controls, trials = {"tpu": [args.calibration]}, [], []
    if args.cpu:
        checks["cpu"] = args.cpu
    reports = {k: {} for k in checks}
    for task in sorted(EXCLUDE):
        dirs = [*root.glob(f"dataset/problems/L*/{task}"), root / "tasks" / task]
        directory = next(d for d in dirs if (d / "task.json").exists())
        spec = {w["id"]: w["timed"] for w in read(directory / "task.json")["workloads"]}
        files = {p.name: digest(p) for p in [directory / "task.json", *sorted(directory.glob("*.py"))]}
        for platform, roots in checks.items():
            reports[platform][task] = calibration(roots, platform, task, directory, spec, files)
        if task not in AMENDED:
            continue
        labels = ["baseline"] + (["shipped"] if "shipped.py" in files else [])
        labels.extend(Path(k).stem for k in files if k.endswith("_xla.py"))
        common = dict(task=task, files=files, evaluator=evaluator)
        for label in labels:
            key = f"aa/{task}" if label == "baseline" else f"extra-aa/{task}/{label}"
            unit = extract(args.out / key, dict(common, key=key, labels=[label]), spec, seed)
            controls.append(dict(task=task, label=label, unit=unit))
        for r in manifest:
            if r["task"] != task:
                continue
            key = f'r{r["round"]}/{task}/{r["agent"]}'
            job = dict(common, key=key, labels=labels, **{k: r[k] for k in ("id", "agent", "round", "solution_sha256")})
            unit = extract(args.out / key, job, spec, seed)
            failures = [w for w in spec if unit and any(read(p)["workloads"][w]["error"]
                        for p in (args.out / key).glob("solution[1-4].json"))]
            trials.append(dict(task=task, id=r["id"], round=r["round"], agent=ALIASES[r["agent"]],
                               unit=unit, failed_workloads=failures))
    return dict(calibration=reports, controls=controls, trials=trials)


def performance(row):
    grade, result = inspect(row, [], {})
    require(result is not None, f"Missing measurement on {row['task']}")
    speed = result.get("speedup")
    return dict(grade=grade, clock=result["clock"], gm=geometric_mean(speed.values()) if speed else None,
                severe=min(speed.values()) < 1/1.05 if speed else None,
                excluded=[k for k in row["unit"]["labels"] if any(p["failed"] for p in row["unit"]["runs"][k])])


def summarize(main, stress):
    analyze(main)
    original = {r["id"]: r for r in main["trials"] if r["task"] in AMENDED}
    amended = {r["id"]: r for r in stress["trials"]}
    require(len(original) == 30 and len(stress["trials"]) == 31 and amended.keys() == original.keys() | {617},
            "Expected 30 paired trials plus diagnostic 617")
    controls = {r["task"] + "/" + r["label"]: performance(r) for r in stress["controls"]}
    expected = {r["task"] + "/" + r["label"] for r in main["controls"] if r["task"] in AMENDED}
    require(len(controls) == len(stress["controls"]) == 13 and controls.keys() == expected, "Incomplete controls")
    rows = []
    for i, r in original.items():
        other = amended[i]
        require(all(r[k] == other[k] for k in ("task", "agent", "round")), "Trial identity mismatch")
        rows.append(dict(id=i, task=r["task"], agent=r["agent"], original=performance(r),
                         amended=performance(other), failed_workloads=other["failed_workloads"]))
    diag = amended[617]
    require((diag["task"], diag["agent"], diag["round"]) == ("rope_llama3", "C", 3), "Unexpected diagnostic")
    totals = {}
    for side in ("original", "amended"):
        values = [r[side] for r in rows]
        timed = [v for v in values if v["gm"] is not None]
        totals[side] = dict(grades=Counter(v["grade"] for v in values), measured=len(timed),
                            severe=sum(v["severe"] for v in timed), gm_above_one=sum(v["gm"] > 1 for v in timed))
    checks = {}
    for platform, tasks in stress["calibration"].items():
        require(tasks.keys() == EXCLUDE, "Missing calibration task")
        mutants = [hits for t in tasks.values() for hits in t["rejected"].values()]
        checks[platform] = dict(tasks=tasks, passed=sum(t["passed"] for t in tasks.values()),
                                cases=sum(t["cases"] for t in tasks.values()), mutants=len(mutants),
                                caught=sum(bool(hits) for hits in mutants))
    require("tpu" in checks, "Missing TPU calibration")
    transitions = Counter(r["original"]["grade"] + "/" + r["amended"]["grade"] for r in rows)
    return dict(totals=totals, transitions=transitions, paired=rows, controls=controls, calibration=checks,
                diagnostic=dict(id=617, failed_workloads=diag["failed_workloads"], **performance(diag)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", required=True, type=Path)
    for name in ("repo", "manifest", "out", "calibration", "export", "replay"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--cpu", action="append", type=Path)
    args = p.parse_args()
    private = (args.repo, args.manifest, args.out, args.calibration)
    if (args.replay and any((*private, args.export, args.cpu))) or (not args.replay and not all(private)):
        p.error("Choose --replay or supply --repo --manifest --out --calibration")
    stress = read(args.replay) if args.replay else export(args)
    report = summarize(read(args.main), stress)
    if args.export:
        with args.export.open("x") as f:
            json.dump(stress, f, allow_nan=False, separators=(",", ":"))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
