"""Run from the repository root: python3 -m paper.figures.replay_study results/agents-study-2026-12-15 [OUT_JSON]."""

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import geometric_mean
from unittest.mock import patch

from tkb import score

DEV = {"rmsnorm_eps1e-6", "router_softmax_topk_renorm", "attention_decode_gqa",
       "swiglu_mlp", "qwen3_4b_layer_decode", "dense_decoder_stack_decode"}


def comparators(folder):
    # Match score_agents_tpu.sh: shipped first, then variants, skipping incorrect pairs.
    first = sorted(folder.glob("[a-z]*1.json"), key=lambda f: (f.name != "shipped1.json", f.name))
    for path in first:
        name = path.stem[:-1]
        files = [path, folder / f"{name}2.json"]
        if not any(w["error"] for f in files for w in json.loads(f.read_text())["workloads"].values()):
            yield name, files


def taskwide(result):
    # Widen the baseline band only. Each solution still has its own per-workload spread.
    tau = max(result["noise_threshold"].values())
    ratios = result["speedup"]
    if min(ratios.values()) < 1 / tau:
        return 1
    return 3 if any(s > max(tau, result["faster_threshold"][w]) for w, s in ratios.items()) else 2


def main(root, export=None):
    trials = []
    study = json.loads((root / "analysis.json").read_text())
    tasks = sorted(set(study["per_task"]) - DEV)
    assert len(tasks) == study["tasks"]["primary"]
    agents = study["agents"]
    rungs = {a: {t: [] for t in tasks} for a in agents}
    counts, clocks, positive = Counter(), Counter(), Counter()
    wins = {a: Counter() for a in agents}
    for task in tasks:
        extra = list(comparators(root / "comparators" / task))
        for agent in agents:
            for rnd in ("r1", "r2", "r3"):
                folder = root / rnd / task / agent
                path = folder / "score.json"
                trial = dict(agent=agent, task=task, round=int(rnd[1]), grade=-1, clock=None, pallas=None,
                             host=-1, plain=-1, taskwide=-1, workload=[], source=[], ratio=[], tau=[], gamma=[])
                trials.append(trial)
                counts["attempts"] += 1
                if not path.exists():
                    counts["missing"] += 1
                    rungs[agent][task].append(0)
                    continue
                saved = json.loads(path.read_text())
                baseline = sorted(folder.glob("baseline[1-4].json"))
                solution = sorted(folder.glob("solution[1-4].json"))
                assert len(baseline) == len(solution) in (2, 4), folder
                result = score.score(baseline, solution, extra_baselines=extra)
                for key in ("rung", "clock", "fastest_baseline_ms", "speedup", "noise_threshold", "faster_threshold"):
                    assert result.get(key) == saved.get(key), (folder, key)
                rung = result["rung"]
                rungs[agent][task].append(rung)
                trial.update(grade=rung, host=rung, plain=rung, taskwide=rung)
                if rung == 0:
                    continue
                clocks[result["clock"]] += 1
                if geometric_mean(result["speedup"].values()) > 1:
                    positive[rung] += 1
                with patch.object(score, "device_timed", return_value=False):
                    host = score.score(baseline, solution, extra_baselines=extra)["rung"]
                with patch.object(score, "device_timed", return_value=result["clock"] == "device"):
                    plain = score.score(baseline, solution)["rung"]
                taskscores = taskwide(result)
                if export:
                    names = sorted(result["speedup"])
                    trial.update(clock=result["clock"], workload=names, host=host, plain=plain, taskwide=taskscores,
                                 pallas=".pallas_call(" in (folder / "solution.py").read_text())
                    for key, field in (("source", "fastest_baseline"), ("ratio", "speedup"),
                                       ("tau", "noise_threshold"), ("gamma", "faster_threshold")):
                        trial[key] = [result[field][w] for w in names]
                for name, value in (("recorded", rung), ("host", host), ("plain", plain), ("taskwide", taskscores)):
                    counts[f"{name}_changed"] += value != rung
                    wins[agent][name] += value == 3

    assert counts["missing"] == sum(a["causes"].get("no solution", 0) for a in agents.values())
    print("Counts", dict(counts), "correct by clock", dict(clocks))
    print("Geometric mean > 1 by rung", dict(positive), "total", sum(positive.values()))
    for agent, by_task in rungs.items():
        histogram = Counter(v for runs in by_task.values() for v in runs)
        assert [histogram[k] for k in range(4)] == agents[agent]["rung_counts"], agent
        print(agent, "R3 counts", dict(wins[agent]))
    if export:
        # Export only selected measurements. Raw timing files contain the hidden scoring seed.
        export.write_text(json.dumps(trials, allow_nan=False, indent=1) + "\n")
    for a, b in combinations(agents, 2):
        common = [t for t in tasks if min(rungs[a][t] + rungs[b][t]) >= 1]
        hits = [sum(rungs[x][t].count(3) for t in common) for x in (a, b)]
        print(a, b, "shared tasks", len(common), "R3 counts", hits, "of", 3 * len(common))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
