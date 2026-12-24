"""Compare ten post hoc compiled routes with the earlier arithmetic replay.

Use --dispatch dispatch-replay-report.json in both modes.
Private: --repo ROUTE_REPO --manifest TEN.json --out RESULTS --export route-data.json
Public:  --replay route-data.json
"""

import argparse
import ast
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean as gm

if Path(__file__).with_name("analyze_fresh.py").is_file():
    from analyze_fresh import ALIASES, digest, extract, inspect, read, require
else:
    from validation.analyze_fresh import ALIASES, digest, extract, inspect, read, require

ROUNDS = {347: 3, 481: 2, 492: 1, 528: 1, 536: 3, 585: 1, 597: 1, 630: 1, 643: 2, 722: 3}
GATHER = "ragged_gather_reduce"


def reference(report):
    old = {}
    for r in report["changed_or_unresolved"]:
        route = r["mean"]["route"]
        if route == r["floor"]["route"]:
            continue
        i, = set(route.values())
        hybrid = r["dispatch"]["route"]
        require(i not in old and hybrid.keys() == route.keys() and set(hybrid.values()) == {None, i}
                and list(hybrid.values()).count(None) == 1, "Unexpected historical route")
        old[i] = r
    require(old.keys() == ROUNDS.keys() and len({r["task"] for r in old.values()}) == 6, "Wrong ten decisions")
    return old


def export(args, old):
    root = args.repo
    manifest = read(args.manifest)
    jobs = {r["id"]: r for r in manifest}
    require(len(manifest) == 10 and jobs.keys() == old.keys(), "Wrong routed manifest")
    seed = int((args.out / "seed").read_text())
    paths = ["validation/scan_solution.py", "validation/score_parallel.py", "validation/score_fresh.py",
             "tkb/harness.py", "tkb/score.py", "tkb/route_support.py"]
    evaluator = {Path(k).name: digest(root / k) for k in paths}
    require("route_support" in (root / "tkb/harness.py").read_text(), "Need the routed harness")
    tree = ast.parse((root / "tkb/route_support.py").read_text())
    config = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id in {"ROUTES", "SHAPES"}}
    signatures = {(r["task"], w) for r in old.values() for w in r["dispatch"]["route"]}
    require(config["ROUTES"].keys() == old.keys() and config["SHAPES"].keys() == signatures,
            "Unexpected route configuration")
    trials, controls = [], []
    for task in sorted({r["task"] for r in old.values()}):
        dirs = [*root.glob(f"dataset/problems/L*/{task}"), root / "tasks" / task]
        directory, = [d for d in dirs if (d / "task.json").is_file()]
        spec = read(directory / "task.json")
        ws = {w["id"]: w["timed"] for w in spec["workloads"]}
        require(spec["name"] == task and len({config["SHAPES"][task, w] for w in ws if ws[w]}) == sum(ws.values()),
                "Wrong task or ambiguous signature")
        files = {p.name: digest(p) for p in [directory / "task.json", *directory.glob("*.py")]}
        labels = ["baseline"] + (["shipped"] if "shipped.py" in files else [])
        labels += sorted(Path(k).stem for k in files if k.endswith("_xla.py"))
        common = dict(task=task, files=files, evaluator=evaluator)
        for label in labels:
            key = f"aa/{task}" if label == "baseline" else f"extra-aa/{task}/{label}"
            unit = extract(args.out / key, dict(common, key=key, labels=[label]), ws, seed)
            controls.append(dict(task=task, label=label, unit=unit))
        for i, history in old.items():
            if history["task"] != task:
                continue
            r, plan = jobs[i], config["ROUTES"][i]
            require(r["task"] == plan["task"] == task and ALIASES[r["agent"]] == history["agent"]
                    and r["round"] == ROUNDS[i] and r["solution_sha256"] == plan["sha256"], "Source mismatch")
            route = history["dispatch"]["route"]
            require(route.keys() == plan["ratios"].keys() == {w for w in ws if ws[w]}
                    and plan["fallback"] == labels[-1], "Wrong routed workloads or baseline")
            for w in spec["workloads"]:
                if not w["timed"]:
                    continue
                name, axes = w["id"], w["axes"]
                shape = tuple(tuple(axes.get(a, a) for a in x["shape"]) for x in spec["inputs"].values())
                require(shape == config["SHAPES"][task, name], "Wrong routed shape")
                s = plan["ratios"][name]
                require(isfinite(s) and s > 0 and route[name] == (i if s > 1 else None), "Changed branch")
            key = f'r{r["round"]}/{task}/{r["agent"]}'
            job = dict(common, key=key, labels=labels, **{k: r[k] for k in ("id", "agent", "round", "solution_sha256")})
            unit = extract(args.out / key, job, ws, seed)
            trials.append(dict(id=i, task=task, agent=history["agent"], round=r["round"], unit=unit))
    return dict(trials=trials, controls=controls)


def outcome(grade, speed, clock):
    if not speed:
        return dict(grade=grade, clock=clock, gm=None, severe=None, worst=None, worst_pct=None, speedup=None)
    require(all(isfinite(x) and x > 0 for x in speed.values()), "Invalid speedup")
    w = min(speed, key=speed.get)
    return dict(grade=grade, clock=clock, gm=gm(speed.values()), severe=speed[w] < 1/1.05,
                worst=w, worst_pct=100*(1/speed[w]-1), speedup=speed)


def projected(record):
    speed = record["speedup"]
    require(not record["gaps"] and speed.keys() == record["route"].keys(), "Incomplete earlier replay")
    r = outcome(record["grade"], speed, None)
    r["source_clock"] = "device" if any(i is not None for i in record["route"].values()) else None
    require(isclose(r["gm"], record["gm"]) and r["severe"] == record["known_severe"], "Earlier replay mismatch")
    return r


def measured(row, labels, names):
    unit = row["unit"]
    require(unit and unit["labels"] == labels, "Missing measurement or comparator mismatch")
    for group in unit["runs"].values():
        for p in group:
            require(p["times"].keys() <= names and (p["failed"] or p["times"].keys() == names),
                    "Wrong measured workloads")
    grade, result = inspect(row, [], {})
    winners = {w: labels[0] if k == "baseline" else k for w, k in result.get("fastest_baseline", {}).items()}
    return dict(outcome(grade, result.get("speedup"), result["clock"]), winners=winners)


def summary(values):
    valid = [r for r in values if r["gm"] is not None]
    return dict(n=len(values), evaluable=len(valid), grades=Counter(r["grade"] for r in values),
                r3=sum(r["grade"] == "R3" for r in valid), severe=sum(r["severe"] for r in valid),
                gm=gm(r["gm"] for r in valid) if valid else None,
                worst_pct=max((r["worst_pct"] for r in valid), default=None))


def analyze(data, report):
    old = reference(report)
    trials = {r["id"]: r for r in data["trials"]}
    require(len(data["trials"]) == 10 and trials.keys() == old.keys(), "Incomplete compiled routes")
    rows, expected = [], {}
    for i, n in ROUNDS.items():
        h, row = old[i], trials[i]
        task, agent = h["task"], h["agent"]
        require((row["task"], row["agent"], row["round"]) == (task, agent, n), "Mismatched identity")
        route = h["dispatch"]["route"]
        labels = ["baseline", "shipped"] if task == GATHER else ["baseline"]
        for label in labels:
            require(expected.setdefault((task, label), set(route)) == set(route), "Task workload drift")
        new = measured(row, labels, set(route))
        rows.append(dict(id=i, task=task, agent=agent, round=n, route=route, fallback=labels[-1],
                         mean=projected(h["mean"]), floor=projected(h["floor"]),
                         dispatch=projected(h["dispatch"]), compiled=new))
    controls = {(r["task"], r["label"]): r for r in data["controls"]}
    require(len(data["controls"]) == 7 and controls.keys() == expected.keys(), "Wrong control inventory")
    aa = {f"{t}/{k}": measured(r, [k], expected[t, k]) for (t, k), r in controls.items()}
    totals = {k: summary([r[k] for r in rows]) for k in ("mean", "floor", "dispatch", "compiled")}
    for k in ("mean", "floor", "dispatch"):
        saved = report["samples"]["changed"][k]
        require(all(totals[k][f] == saved[f] for f in ("n", "grades", "evaluable", "r3", "severe"))
                and isclose(totals[k]["gm"], saved["gm"]), "Earlier totals disagree")
    return dict(scope="Post hoc. Earlier dispatch combines device ratios and unit fallbacks. Compiled, optional original and controls use new timings.",
                totals=totals, clocks=Counter(r["compiled"]["clock"] or "ungraded" for r in rows),
                rows=rows, controls=aa, control_totals=summary(list(aa.values())))


def export_original(args):
    root = args.original_repo
    paths = ["validation/scan_solution.py", "validation/score_parallel.py", "validation/score_fresh.py",
             "tkb/harness.py", "tkb/score.py"]
    evaluator = {Path(k).name: digest(root / k) for k in paths}
    require("route_support" not in (root / "tkb/harness.py").read_text(), "Expected original harness")
    seed = int((args.original_out / "seed").read_text())
    require(seed == int((args.out / "seed").read_text()), "Different scoring inputs")
    rows = []
    for r in read(args.manifest):
        task = r["task"]
        key = f'r{r["round"]}/{task}/{r["agent"]}'
        folder = args.original_out / key
        a, b = (read(path / "meta.json") for path in (folder, args.out / key))
        require((a["host"], a["chip"]) == (b["host"], b["chip"]), "Different host or chip")
        require(a["start"] < a["end"] <= b["start"] < b["end"] or
                b["start"] < b["end"] <= a["start"] < a["end"], "Invalid or overlapping intervals")
        first = "original" if a["start"] < b["start"] else "compiled"
        dirs = [*root.glob(f"dataset/problems/L*/{task}"), root / "tasks" / task]
        directory, = [d for d in dirs if (d / "task.json").is_file()]
        files = {p.name: digest(p) for p in [directory / "task.json", *directory.glob("*.py")]}
        require(files == b["job"]["files"], "Task changed between paired runs")
        ws = {w["id"]: w["timed"] for w in read(directory / "task.json")["workloads"]}
        job = dict(b["job"], evaluator=evaluator)
        unit = extract(folder, job, ws, seed)
        rows.append(dict(task=task, id=r["id"], first=first, unit=unit))
    return rows


def compare_original(results, originals):
    records = {r["id"]: r for r in originals}
    require(len(originals) == 10 and records.keys() == ROUNDS.keys(), "Incomplete original pairs")
    rows = results["rows"]
    for row in rows:
        raw = records[row["id"]]
        require(raw["task"] == row["task"] and raw["first"] in ("original", "compiled"), "Bad pair")
        labels = ["baseline", "shipped"] if row["task"] == GATHER else ["baseline"]
        row["original"] = measured(raw, labels, set(row["route"]))
        row["first"] = raw["first"]
    results["totals"]["original"] = summary([r["original"] for r in rows])
    results["original_clocks"] = Counter(r["original"]["clock"] or "ungraded" for r in rows)
    results["first"] = Counter(r["first"] for r in rows)
    paired = [r for r in rows if r["original"]["clock"] == r["compiled"]["clock"]
              and all(r[k]["gm"] is not None for k in ("original", "compiled"))]
    results["paired"] = {k: summary([r[k] for r in paired]) for k in ("original", "compiled")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dispatch", type=Path, required=True)
    for name in ("repo", "manifest", "out", "export", "replay", "original-out", "original-repo"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    private = (args.repo, args.manifest, args.out, args.export)
    if (args.replay and any(private)) or (not args.replay and not all(private)):
        p.error("Choose --replay or supply --repo --manifest --out --export")
    if bool(args.original_out) != bool(args.original_repo) or (args.original_out and args.replay):
        p.error("Use --original-out and --original-repo together during private export only")
    report = read(args.dispatch)
    data = read(args.replay) if args.replay else export(args, reference(report))
    if args.original_out:
        data["original"] = export_original(args)
    results = analyze(data, report)
    if "original" in data:
        compare_original(results, data["original"])
    if args.export:
        with args.export.open("x") as stream:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps(results, allow_nan=False, indent=2))
