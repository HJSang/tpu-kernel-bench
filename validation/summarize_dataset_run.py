"""Summarize a run_dataset_tpu.sh output directory: per problem and output, the worst error as a multiple
of the bound and the share of elements outside it (from error-calibration.json, all workloads and input
sets), whether that passes the harness rule, and per timed workload the median baseline time of the two
fresh processes and their spread.

usage: python validation/summarize_dataset_run.py <run_dir> [--json out.json]
"""
import argparse
import json
import pathlib
import statistics

from tkb import harness


def find_task(name):
    for root in (pathlib.Path("dataset/problems"), pathlib.Path("tasks")):
        hits = list(root.glob(f"**/{name}/task.json"))
        if hits:
            return harness.load_task(hits[0].parent)
    raise FileNotFoundError(name)


def calibration(task, path):
    if not path.exists():
        return {"error": "no calibration file"}
    rows, errors = {}, []
    for r in json.loads(path.read_text())["records"]:
        if "error" in r:
            errors.append(f"{r['workload']}: {r['error'][:200]}")
            continue
        for name, m in r["outputs"].items():
            tol = task["tolerance"] | task["outputs"][name].get("tolerance", {})
            c = rows.setdefault(name, {"worst": 0.0, "fraction_outside": 0.0, "not_compared": 0,
                                       "allowed_outside": 1 - tol.get("fraction", 1.0)})
            c["worst"] = max(c["worst"], m.get("worst_ratio_to_tolerance", 0.0))
            c["fraction_outside"] = max(c["fraction_outside"], m.get("fraction_outside", 0.0))
            c["not_compared"] += m.get("not_compared", 0)
    for c in rows.values():
        c["pass"] = c["fraction_outside"] <= c["allowed_outside"] and c["worst"] <= harness.OUTLIER_SLACK
    return {"outputs": rows, "errors": errors}


def timing(d):
    runs = [json.loads(p.read_text()) for p in sorted(d.glob("baseline*.json"))]
    out = {}
    for run in runs:
        for w, e in run["workloads"].items():
            if e.get("error"):
                out.setdefault(w, {})["error"] = e["error"][:200]
            elif e.get("samples_ms"):
                out.setdefault(w, {}).setdefault("medians_ms", []).append(statistics.median(e["samples_ms"]))
    for w in out.values():
        m = w.get("medians_ms", [])
        if len(m) == 2:
            w["spread"] = max(m) / min(m) - 1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--json")
    a = p.parse_args()
    summary = {}
    for d in sorted(x for x in pathlib.Path(a.run_dir).iterdir() if x.is_dir()):
        task = find_task(d.name)
        summary[d.name] = {"level": task.get("level"), "calibration": calibration(task, d / "error-calibration.json"),
                           "timing": timing(d)}
    for name, s in summary.items():
        cal = s["calibration"]
        ok = not cal.get("errors") and "error" not in cal and all(c["pass"] for c in cal["outputs"].values())
        worst = ", ".join(f"{o} {c['worst']:.2g}x/{c['fraction_outside']:.1e}" for o, c in cal.get("outputs", {}).items())
        times = ", ".join(f"{w} {statistics.median(t['medians_ms']):.3g}ms" for w, t in s["timing"].items() if t.get("medians_ms"))
        print(f"{'PASS' if ok else 'FAIL'} {name}: {worst} {cal.get('errors') or cal.get('error') or ''} | {times}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
