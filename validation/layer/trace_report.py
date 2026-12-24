"""Extract XLA prefill events from private traces, or summarize the portable JSON."""
import json
from pathlib import Path
from statistics import median
import sys

VARIANTS = ("plain", "packed", "split")


def extract(folder, variant):
    import jax.profiler

    checked = json.loads((folder / "checked.json").read_text())
    if checked != dict(variant=variant, calls=30):
        raise ValueError("Missing checked calls")
    trace, = folder.rglob("*.xplane.pb")
    planes = jax.profiler.ProfileData.from_file(str(trace)).planes
    plane, = [p for p in planes if p.name == "/device:TPU:0"]
    runs, = [list(line.events) for line in plane.lines if line.name == "XLA Modules"]
    ops, = [list(line.events) for line in plane.lines if line.name == "XLA Ops"]
    hlo = (folder / "hlo.txt").read_text()
    labels, events = {}, []
    for op in ops:
        name = op.name.split()[0]
        if " = bf16[8192,19456]" in op.name and " fusion(" in op.name:
            key = "pack"
        elif " = bf16[8192,9728]" in op.name and " custom-call(" in op.name:
            key = "activation"
        elif "%w_down." in op.name and " fusion(" in op.name:
            key = "down"
        else:
            continue
        line, = [s.strip() for s in hlo.splitlines() if s.startswith("  " + name + " = ")]
        labels[key] = line.split(", backend_config=")[0].split(", frontend_attributes=")[0]
        events.append((key, op))
    rows = []
    for run in runs:
        group = [(k, e) for k, e in events if run.start_ns <= e.start_ns and e.end_ns <= run.end_ns]
        if len(group) != len(labels) or len(dict(group)) != len(labels):
            raise ValueError("Incomplete operation sequence")
        rows.append(dict(layer=run.duration_ns, **{k: e.duration_ns for k, e in group}))
    return dict(labels=labels, calls_ns=rows)


def summarize(data):
    report = {}
    for host in range(2):
        for variant in VARIANTS:
            runs = [data[f"{host}-{r}-{variant}"] for r in range(3)]
            keys = {"down", "layer"}
            if variant != "plain":
                keys.add("activation")
            if variant == "packed":
                keys.add("pack")
            for run in runs:
                if set(run["labels"]) != keys - {"layer"} or len(run["calls_ns"]) != 30:
                    raise ValueError("Unexpected XLA operations or call count")
                for row in run["calls_ns"]:
                    if set(row) != keys or not all(0 < x <= row["layer"] for x in row.values()):
                        raise ValueError("Invalid duration")
            report[f"{host}-{variant}"] = {
                k: [median(c[k] for c in run["calls_ns"]) / 1000 for run in runs] for k in sorted(keys)
            }
    return report


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.is_dir():
        records = {f"{h}-{r}-{v}": extract(path / (("" if r == 0 else f"r{r}-") + f"{h}-{v}"), v)
                   for h in range(2) for r in range(3) for v in VARIANTS}
        summarize(records)
        print(json.dumps(records, allow_nan=False))
    else:
        print(json.dumps(summarize(json.loads(path.read_text())), indent=2, allow_nan=False))
