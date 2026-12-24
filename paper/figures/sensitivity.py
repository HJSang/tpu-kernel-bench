"""Descriptive checks on the primary study. Run python3 sensitivity.py trials.json."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

from paired_study import AGENTS, DEV, ROUNDS, metrics

PLACEHOLDERS = {"flash_attention_fwd", "flash_attention_bwd", "grouped_matmul_fwd", "ragged_paged_attention"}
PROVISIONAL = {"mxfp4_linear_gptoss", "kda_fwd_bwd"}


def summarize(rows):
    keys = ("missing", "correct", "device_timed", "host_timed", "any_gain", "r3", "every", "selective", "strict_5", "gm")
    out = {k: sum(r["flags"][k] for r in rows) for k in keys}
    out["missing_tasks"] = len({r["task"] for r in rows if r["flags"]["missing"]})
    out.update(attempts=len(rows), gm_by_grade=Counter(r["grade"] for r in rows if r["flags"]["gm"]))
    for key in ("correct", "r3", "selective"):
        hits = [r for r in rows if r["flags"][key]]
        out[key + "_tasks"] = len({r["task"] for r in hits})
        out[key + "_pallas_string"] = sum(r["pallas"] for r in hits)
    selective = [r for r in rows if r["flags"]["selective"]]
    peaks = [max(r["ratio"]) for r in selective]
    out["selective_median_peak"] = median(peaks) if peaks else None
    out["selective_over_2"] = sum(x > 2 for x in peaks)
    out["selective_within_1pct"] = sum(any(.99 <= s <= 1.01 for s in r["ratio"]) for r in selective)
    return out


def analyze(records):
    tasks = {r["task"] for r in records}
    data = {(r["agent"], r["task"], r["round"]): dict(r, flags=metrics(r)) for r in records}
    if len(tasks) != 52 or tasks & DEV or len(data) != len(records) or data.keys() != set(product(AGENTS, tasks, ROUNDS)):
        raise ValueError("Expected one trial for every primary task, agent and round")
    rows = list(data.values())
    if any(len(r["source"]) != len(r["ratio"]) for r in rows):
        raise ValueError("Each timing needs its comparator label")
    sources = {t: {s for r in rows if r["task"] == t for s in r["source"]} for t in tasks}
    if any(len(v) != 1 for v in sources.values()):
        raise ValueError("The source split requires a single winning comparator per task")
    host = {r["task"] for r in rows if r["clock"] == "host"}
    retained = tasks - host - PLACEHOLDERS - PROVISIONAL - {"rope_llama3"}
    correct = Counter((r["agent"], r["task"]) for r in rows if r["flags"]["correct"])

    def shared(agents, minimum=3):
        return {t for t in tasks if all(correct[a, t] >= minimum for a in agents)}

    def subset(selected, agents=AGENTS):
        return dict(tasks=len(selected), agents={
            a: summarize([data[a, t, i] for t in sorted(selected) for i in ROUNDS]) for a in agents})

    replay = {}
    for k in ("grade", "taskwide", "plain", "host"):
        replay[k] = dict(changed=sum(r[k] != r["grade"] for r in rows),
                         r3={a: sum(r[k] == 3 for r in rows if r["agent"] == a) for a in AGENTS})
    out = dict(overall=summarize(rows), primary=subset(tasks), replay=replay,
               source_tasks=Counter(next(iter(v)) for v in sources.values()),
               source_r3=Counter(r["source"][0] for r in rows if r["flags"]["r3"]),
               host_tasks=sorted(host), without_host=subset(tasks - host), retained=subset(retained),
               device_only=summarize([r for r in rows if r["clock"] == "device"]),
               three_way=subset(shared(AGENTS[:3]), AGENTS[:3]))
    for other in AGENTS[1:3]:
        pair = (AGENTS[0], other)
        common = shared(pair)
        out[other] = dict(shared=subset(common, pair), relaxed=subset(shared(pair, 1), pair),
                          retained=subset(common & retained, pair))
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
