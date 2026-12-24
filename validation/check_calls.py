"""Verify per-call milliseconds against the main retest. Run python check_calls.py portable.json calls.json."""

from collections import Counter
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

if Path(__file__).with_name("analyze_fresh.py").is_file():
    from analyze_fresh import inspect, read, require
else:
    from validation.analyze_fresh import inspect, read, require


def canonical(row):
    return json.dumps(row, sort_keys=True, allow_nan=False)


def reduce_samples(samples, clock, totals, where):
    require(isinstance(samples, list) and len(samples) in (0, 30), f"Bad {clock} sample count at {where}")
    require(all(type(x) in (int, float) and isfinite(x) and x > 0 for x in samples),
            f"Invalid {clock} duration at {where}")
    totals[clock + "_calls"] += len(samples)
    totals["medians"] += bool(samples)
    return median(samples) if samples else None


def rebuild(raw, expected, totals, where):
    row = deepcopy(raw)
    unit = row["unit"]
    require(unit and "recorded" not in unit, f"Missing unit or embedded score at {where}")
    runs = unit["runs"]
    first = runs[unit["labels"][0]]
    repeat = False
    for label, group in runs.items():
        for i, process in enumerate(group, 1):
            totals["processes"] += 1
            totals["failed_processes"] += process["failed"]
            for w, (host, device, width) in process["times"].items():
                location = f"{where}/{label}{i}/{w}"
                h = reduce_samples(host, "host", totals, location)
                d = reduce_samples(device, "device", totals, location)
                require(width in (1, 30, None), f"Invalid trace width at {location}")
                if group is first and i == 1:
                    repeat |= any(x < 0.01 for x in device)
                process["times"][w] = [h, d, width]
                totals["timed_records"] += 1
    require(len(first) == (4 if repeat else 2), f"Wrong short-call repeat count at {where}")
    unit["recorded"] = expected["unit"]["recorded"]
    require(canonical(row) == canonical(expected), f"Metadata or median mismatch at {where}")
    return row


def check(portable, calls):
    sizes = {"trials": 206, "controls": 66}
    require(calls.keys() == sizes.keys(), "Expected only trials and controls")
    totals, reports, gaps, masks = Counter(), {}, [], {}
    for group, size in sizes.items():
        raw, expected = calls[group], portable[group]
        require(isinstance(raw, list) and len(raw) == len(expected) == size, f"Incomplete {group}")
        grades, clocks = Counter(), Counter()
        for i, (source, target) in enumerate(zip(raw, expected)):
            row = rebuild(source, target, totals, f"{group}[{i}]")
            grade, result = inspect(row, gaps, masks)
            grades[grade] += 1
            clocks[result["clock"] or "ungraded"] += 1
        reports[group] = dict(rows=size, grades=grades, clocks=clocks)
    return dict(totals=totals, profile_gaps=len(gaps), **reports)


if __name__ == "__main__":
    portable, calls = sys.argv[1:]
    print(json.dumps(check(read(Path(portable)), read(Path(calls))), indent=2))
