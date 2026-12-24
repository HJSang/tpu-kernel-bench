"""Audit the RoPE follow-up with analyze_fresh.py and summarize_stress.py.

Private: --follow received/follow --manifest stress.json --export rounding-data.json
Public:  --replay rounding-data.json
"""

import argparse
import json
from pathlib import Path

if Path(__file__).with_name("analyze_fresh.py").is_file():
    from analyze_fresh import ALIASES, digest, extract, read, require
    from summarize_stress import calibration, performance
else:
    from validation.analyze_fresh import ALIASES, digest, extract, read, require
    from validation.summarize_stress import calibration, performance

TASK = "rope_llama3"
SPEC = {"odd_tokens": False, "llama31_8b_prefill_8192": True, "llama31_8b_decode_b64": True}
TRIALS = {615: ("C", 1), 617: ("C", 3), 618: ("B", 1), 622: ("A", 2), 624: ("E", 1), 627: ("D", 1)}
MUTANTS = {"no_llama3_scaling", "interleaved_pairs", "theta_10000", "round_only_after_sum"}
METHODS = {"integer": "lax.bitcast_convert_type", "precision": "lax.reduce_precision"}


def export(args):
    require(digest(args.manifest) == "3479fb7b2997b37300851c75b4102a70b964764f09c1e91a6a5cceaf5d4ba641",
            "Changed stress manifest")
    checks, sources = {}, {}
    for method, marker in METHODS.items():
        root = args.follow / method
        path = root / "dataset/problems/L1" / TASK
        spec = read(path / "task.json")
        require(spec["name"] == TASK and [(w["id"], w["timed"]) for w in spec["workloads"]] == list(SPEC.items()),
                "Unexpected task or workload order")
        require(marker in (path / "baseline.py").read_text(), "Wrong rounding method")
        files = {p.name: digest(p) for p in [path / "task.json", *path.glob("*.py")]}
        sources[method] = files
        checks[method] = calibration([root / "check"], "tpu", TASK, path, SPEC, files)
    require({k for k in sources["integer"] if sources["integer"][k] != sources["precision"].get(k)} == {"baseline.py"}
            and sources["integer"].keys() == sources["precision"].keys(), "Expected a baseline-only change")
    root = args.follow / "integer"
    results = root / "results"
    seed = int((results / "seed").read_text())
    paths = ["validation/scan_solution.py", "validation/score_parallel.py", "validation/score_fresh.py",
             "tkb/harness.py", "tkb/score.py"]
    evaluator = {Path(k).name: digest(root / k) for k in paths}
    rows = []
    for r in [None] + [r for r in read(args.manifest) if r["task"] == TASK]:
        key = f'r{r["round"]}/{TASK}/{r["agent"]}' if r else f"aa/{TASK}"
        job = dict(key=key, task=TASK, labels=["baseline"], files=sources["integer"], evaluator=evaluator)
        if r:
            require((ALIASES[r["agent"]], r["round"]) == TRIALS[r["id"]], "Unexpected frozen trial")
            job.update({k: r[k] for k in ("id", "agent", "round", "solution_sha256")})
        folder = results / key
        unit = extract(folder, job, SPEC, seed)
        require(unit is not None, "Missing integer score")
        for label, runs in unit["runs"].items():
            for i, run in enumerate(runs, 1):
                raw = read(folder / f"{label}{i}.json")["workloads"]
                run["failed_workloads"] = [w for w in SPEC if raw[w]["error"]]
        rows.append(dict(id=r["id"] if r else None, task=TASK, unit=unit))
    return dict(calibration=checks, integer=rows)


def check_summary(report):
    failures, hits = report["failures"], report["rejected"]
    require(report["cases"] == 12 and hits.keys() == MUTANTS, "Incomplete calibration")
    for pairs in [failures, *hits.values()]:
        require(all(w in SPEC and type(i) is int and 0 <= i < 4 for w, i in pairs)
                and len({(w, i) for w, i in pairs}) == len(pairs), "Invalid calibration cases")
    require(all(w == "odd_tokens" for cases in hits.values() for w, _ in cases), "Unexpected mutant case")
    require(report["passed"] == (not failures and all(hits.values())), "Calibration verdict mismatch")
    counts = {w: sum(name == w for name, _ in failures) for w in SPEC}
    return dict(cases=12, failures=failures, rejected=hits, passed=report["passed"],
                failed_workloads=[w for w in SPEC if counts[w]], all_four_failed={w: n == 4 for w, n in counts.items()})


def score_summary(row):
    unit = row["unit"]
    require(row["task"] == TASK and unit["labels"] == ["baseline"], "Unexpected scoring task or comparator")
    result = performance(row)
    for label, runs in unit["runs"].items():
        failed = set()
        for run in runs:
            names = run["failed_workloads"]
            require(set(names) <= SPEC.keys() and bool(names) == run["failed"], "Inconsistent workload failure")
            failed.update(names)
        # A process records only the first error per workload. Repeats use the same inputs.
        result[label] = dict(failed_workloads=sorted(failed), processes=len(runs),
                             all_four_failed={w: None if w in failed else False for w in SPEC})
    return result


def summarize(data):
    checks, rows = data["calibration"], data["integer"]
    require(checks.keys() == METHODS.keys(), "Need both rounding calibrations")
    require(len(rows) == 7 and {r["id"] for r in rows} == {None, *TRIALS}, "Need one A/A and six frozen trials")
    scores = {r["id"]: score_summary(r) for r in rows}
    trials = [dict(id=i, agent=a, round=n, diagnostic=i == 617, **scores[i]) for i, (a, n) in TRIALS.items()]
    return dict(calibration={k: check_summary(v) for k, v in checks.items()}, integer=dict(aa=scores[None], trials=trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("follow", "manifest", "export", "replay"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    private = (args.follow, args.manifest, args.export)
    if (args.replay and any(private)) or (not args.replay and not all(private)):
        parser.error("Choose --replay or supply --follow --manifest --export")
    data = read(args.replay) if args.replay else export(args)
    report = summarize(data)
    if args.export:
        with args.export.open("x") as out:
            json.dump(data, out, allow_nan=False, separators=(",", ":"))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
