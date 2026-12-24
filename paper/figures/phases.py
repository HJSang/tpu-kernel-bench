"""Descriptive phase counts. Run python3 phases.py trials.json next to paired_study.py."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from paired_study import AGENTS, DEV, ROUNDS, metrics

# Primary task.json files with phase "prefill+decode" and exactly two timed workloads.
CANDIDATES = {
    "add_rmsnorm", "clamped_swiglu_gptoss", "gelu_tanh_and_mul", "gemma3_sandwich_norm",
    "moe_experts_deepseek_ep_shard", "moe_layer_gptoss", "qkv_proj_qknorm_rope", "rmsnorm_eps1e-5",
    "rmsnorm_one_plus_w_qwen35", "rope_llama3", "rope_partial_qwen35", "rope_yarn_gptoss",
    "rope_yarn_interleaved_deepseek", "router_sigmoid_grouped_topk", "router_topk_softmax_gptoss",
    "scaled_embedding_gemma3",
}
PHASES = ("prefill", "decode")
OUTCOMES = ("gain", "within", "regression")


def phase(name):
    labels = [p for p in PHASES if p in name]
    return labels[0] if len(labels) == 1 else None


def outcome(row):
    if not metrics(row)["correct"]:
        return "failed_or_missing"
    if len(row["ratio"]) != 2:
        raise ValueError("Expected two speedups for the labeled phase pair")
    result = {}
    for w, s, t, g in zip(row["workload"], row["ratio"], row["tau"], row["gamma"]):
        result[phase(w)] = "gain" if s > g else "regression" if s < 1 / t else "within"
    return "/".join(result[p] for p in PHASES)


def analyze(rows):
    tasks = {r["task"] for r in rows}
    data = {(r["task"], r["agent"], r["round"]): r for r in rows}
    if len(tasks) != 52 or tasks & DEV or len(data) != len(rows) or data.keys() != set(product(tasks, AGENTS, ROUNDS)):
        raise ValueError("Expected the complete primary study")
    eligible = {}
    for t in sorted(CANDIDATES):
        labels = {tuple(sorted(r["workload"])) for r in rows if r["task"] == t and r["grade"] > 0}
        if len(labels) != 1 or len(next(iter(labels))) != 2:
            raise ValueError(f"Expected one consistent workload pair for {t}")
        names = next(iter(labels))
        if {phase(w) for w in names} == set(PHASES):
            eligible[t] = {phase(w): w for w in names}

    def summarize(selected, agents):
        out = dict(tasks=sorted(selected), attempts_per_agent=len(selected) * len(ROUNDS))
        for a in agents:
            hits = [(t, outcome(data[t, a, i])) for t in sorted(selected) for i in ROUNDS]
            counts = Counter(k for _, k in hits)
            bins = ["/".join(x) for x in product(OUTCOMES, repeat=2)] + ["failed_or_missing"]
            out[a] = {k: dict(attempts=counts[k], tasks=sorted({t for t, v in hits if v == k})) for k in bins}
        return out

    report = dict(order=PHASES, workloads=eligible, primary=summarize(eligible, AGENTS))
    for other in ("claude-opus", "claude-fable"):
        pair = ("codex-astra", other)
        shared = {t for t in tasks if all(data[t, a, i]["grade"] > 0 for a in pair for i in ROUNDS)}
        report[other] = dict(shared_tasks=len(shared), phases=summarize(shared & eligible.keys(), pair))
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
