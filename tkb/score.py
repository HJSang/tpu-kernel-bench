"""Combine result files from fresh processes into a rung for one task (rubric 6).

Rungs are strict, each needs the one before:
  R1  correct on every workload
  R2  no slower than the fastest baseline, within the noise threshold, on every timed workload
  R3  faster than it, beyond the threshold, on at least one timed workload
  R4  faster on every timed workload AND passes the composed check (not built yet, so never awarded)

The noise threshold is per timed workload: the larger of the ratio between the slowest and fastest fresh
process of the baseline group that is fastest there and TAU_FLOOR (two processes per side can show a spread
under 1%, smaller than the run-to-run noise) (rubric 4). R3 also needs the speedup to clear the solution's own
spread; R2 does not widen with it, so a noisy solution is not let off a slower median.

Times are device times (the profiled program, tkb.harness device_samples_ms) when every process of every group
has them for every timed workload, host wall-clock otherwise; "clock" in the result says which.

usage: python -m tkb.score --baseline b1.json b2.json [--shipped s1.json s2.json] --solution x1.json x2.json
"""
import argparse
import json
import math
import statistics

TAU_FLOOR = 1.02


def _load_workloads(path):
    with open(path) as fh:
        return json.load(fh)["workloads"]


def device_timed(files):
    """True if every timed workload of every file has device times."""
    runs = [_load_workloads(f) for f in files]
    return all("device_samples_ms" in e for r in runs for e in r.values() if e.get("samples_ms"))


def load(files, key="samples_ms"):
    """(per-process {workload: median ms} for timed workloads, first error or None)."""
    if not files:
        return [], "no result files"
    runs = [_load_workloads(f) for f in files]
    error = next((f"{w}: {e['error']}" for r in runs for w, e in r.items() if e["error"]), None)
    if error:
        return [], error
    if not all(math.isfinite(s) and s > 0 for r in runs for e in r.values() for s in e.get(key, [])):
        return [], "a timing is not a finite positive number"
    medians = [{w: statistics.median(e[key]) for w, e in r.items() if e.get(key)} for r in runs]
    if any(m.keys() != medians[0].keys() for m in medians):
        return [], "fresh processes timed different workloads"
    return medians, None


def across(per_process):
    return {w: statistics.median(p[w] for p in per_process) for w in per_process[0]}


def spread(per_process, w):
    """Slowest over fastest process on workload w (1.0 with one process)."""
    return max(p[w] for p in per_process) / min(p[w] for p in per_process)


def score(baseline, solution, shipped=(), extra_baselines=()):
    every_file = [*baseline, *shipped, *solution, *(f for _, fs in extra_baselines for f in fs)]
    key = "device_samples_ms" if device_timed(every_file) else "samples_ms"
    base, base_error = load(baseline, key)
    if base_error or len(base) < 2 or not base[0]:
        raise SystemExit(f"need two or more correct, timed baseline processes for the noise threshold ({base_error})")
    best, source = across(base), dict.fromkeys(base[0], "baseline")
    groups = [("baseline", baseline)]
    groups += [("shipped", shipped)] if shipped else []
    groups += list(extra_baselines)
    runs = {}
    for name, files in groups:
        candidate, candidate_error = load(files, key)
        if candidate_error:
            raise SystemExit(f"{name} is wrong: {candidate_error}")
        if candidate[0].keys() != best.keys():
            raise SystemExit(f"{name} timed different workloads from the baseline")
        runs[name] = candidate
        for w, ms in across(candidate).items():
            if ms < best[w]:
                best[w], source[w] = ms, name
    sol, sol_error = load(solution, key)
    result = {"clock": "device" if key == "device_samples_ms" else "host", "fastest_baseline": source,
              "fastest_baseline_ms": best, "error": sol_error, "rung": 0}
    if sol_error:
        return result
    result["solution_ms"] = across(sol)
    missing = sorted(set(best) - set(result["solution_ms"]))
    extra = sorted(set(result["solution_ms"]) - set(best))
    if not result["solution_ms"] or missing or extra:
        parts = []
        if not result["solution_ms"]:
            parts.append("no timed workloads")
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"extra {extra}")
        result["error"] = "timed workloads do not match baseline: " + ", ".join(parts)
        return result
    # a group with one process has no spread of its own; the baseline's stands in
    threshold = {w: max(spread(runs[source[w]] if len(runs[source[w]]) >= 2 else base, w), TAU_FLOOR) for w in best}
    faster = {w: max(threshold[w], spread(sol, w)) for w in best}
    speedup = {w: best[w] / ms for w, ms in result["solution_ms"].items()}
    result.update(noise_threshold=threshold, faster_threshold=faster, speedup=speedup, rung=1)
    if all(s >= 1 / threshold[w] for w, s in speedup.items()):
        result["rung"] = 2
        if any(s > faster[w] for w, s in speedup.items()):
            result["rung"] = 3
            result["faster_on_every_workload"] = all(s > faster[w] for w, s in speedup.items())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", nargs="+", required=True)
    p.add_argument("--shipped", nargs="*", default=[])
    p.add_argument("--extra-baseline", action="append", nargs="+", default=[],
                   metavar="FILES", help="another implementation's fresh-process result files")
    p.add_argument("--solution", nargs="+", required=True)
    a = p.parse_args()
    extras = []
    for i, files in enumerate(a.extra_baseline):
        with open(files[0]) as fh:
            name = json.load(fh).get("impl", f"extra_baseline_{i}")
        name = name.rsplit("/", 1)[-1].removesuffix(".py")
        extras.append((name, files))
    print(json.dumps(score(a.baseline, a.solution, a.shipped, extras), indent=1))


if __name__ == "__main__":
    main()
