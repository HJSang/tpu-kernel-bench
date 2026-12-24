"""Write agents/baselines.json, the TPU times the agent prompt shows, from a scoring out_dir's setup phase.

Per timed workload: the fastest of the task's baselines (plain JAX from the four A/A processes, shipped kernel and
*_xla.py from their two processes each), as the median over processes of each process's median device time. Like
the scorer, a task falls back to host wall time when any of its timed runs lacks device times.

usage: python agents/make_baselines.py <out_dir> <date>
"""
import json
import pathlib
import statistics
import sys

out, date = pathlib.Path(sys.argv[1]), sys.argv[2]
result = {"_source": f"fastest baseline per timed workload, device clock, median over processes ({out.name})",
          "_date": date}
for d in sorted(p for p in out.iterdir() if (p / "aa-baseline" / "score.json").exists()):
    groups = {"baseline": sorted((d / "aa-baseline").glob("*[12].json"))}
    for f in sorted(d.glob("*1.json")):
        groups[f.stem[:-1]] = [f, f.with_name(f"{f.stem[:-1]}2.json")]
    runs = {name: [json.loads(f.read_text())["workloads"] for f in files if f.exists()] for name, files in groups.items()}
    timed = [(r, w) for rs in runs.values() for r in rs for w in r if r[w].get("samples_ms") and not r[w]["error"]]
    device = all(r[w].get("device_samples_ms") for r, w in timed)
    key = "device_samples_ms" if device else "samples_ms"
    times = {}
    for name, rs in runs.items():
        for w in rs[0] if rs else []:
            samples = [r[w].get(key) for r in rs]
            if all(samples) and not any(r[w]["error"] for r in rs):
                ms = statistics.median(statistics.median(s) for s in samples)
                if w not in times or ms < times[w][0]:
                    times[w] = (ms, name if device else f"{name}, host clock")
    result[d.name] = {w: {"ms": float(f"{ms:.4g}"), "source": name} for w, (ms, name) in times.items()}
pathlib.Path(__file__).with_name("baselines.json").write_text(json.dumps(result, indent=1) + "\n")
print(f"{len(result) - 2} tasks")
