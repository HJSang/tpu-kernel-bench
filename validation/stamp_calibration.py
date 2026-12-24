"""Mark each task in a validation results directory as calibrated: set "calibrated", "environment",
"calibration_artifact" and a measured "coverage" in its task.json, from its error-calibration.json.
Refuses a task whose baseline does not pass its own bounds. Text edits keep the file's layout.

usage: python validation/stamp_calibration.py <results_dir> "<environment>" [--skip name ...]
"""
import argparse
import json
import pathlib
import re

from validation.summarize_dataset_run import calibration, find_task


def coverage_text(outputs):
    parts = []
    for name, c in outputs.items():
        s = "%s worst %.2gx" % (name, c["worst"])
        if c["fraction_outside"]:
            s += ", %.1e outside" % c["fraction_outside"]
        if c["not_compared"]:
            s += ", %d tie-marked elements not compared" % c["not_compared"]
        parts.append(s)
    return ("plain-JAX baseline on TPU over every workload, four input sets each: " + "; ".join(parts)
            + ". Production input distributions not covered")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir")
    p.add_argument("environment")
    p.add_argument("--skip", nargs="*", default=[])
    a = p.parse_args()
    results = pathlib.Path(a.results_dir)
    stamped = 0
    for d in sorted(x for x in results.iterdir() if x.is_dir() and x.name not in a.skip):
        task = find_task(d.name)
        cal = calibration(task, d / "error-calibration.json")
        assert not cal.get("errors") and all(c["pass"] for c in cal["outputs"].values()), d.name
        path = task["dir"] / "task.json"
        text = re.sub(r'"calibrated": (false|true),( "environment": "[^"]*",\s*"calibration_artifact": "[^"]*",)?',
                      '"calibrated": true, "environment": %s,\n    "calibration_artifact": %s,'
                      % (json.dumps(a.environment), json.dumps(str(d / "error-calibration.json"))),
                      path.read_text(), count=1)
        text = re.sub(r'"coverage": "[^"]*"', lambda m: '"coverage": ' + json.dumps(coverage_text(cal["outputs"])),
                      text, count=1)
        json.loads(text)  # still valid JSON
        path.write_text(text)
        stamped += 1
    print(stamped, "task.json files stamped")


if __name__ == "__main__":
    main()
