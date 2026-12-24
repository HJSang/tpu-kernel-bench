"""Export every dataset problem as one JSONL row (Hugging Face `datasets` reads it with
load_dataset("json", data_files=...)). Each row carries the contract, task spec, and the source of
the reference, baseline, input generator, mutants, and shipped wrapper; `vendor/` helpers
(moe_router_topk_decode, token_logprob_fwd_bwd), extra `*_xla.py` baselines (dense_decoder_stack_decode,
kda_fwd_bwd, linear_softmax_cross_entropy_fwd_bwd), and dataset/fixtures/qwen3_4b.npz (used by
rmsnorm_eps1e-6 and silu_and_mul) stay on disk under tasks/ and dataset/fixtures/.

usage: python dataset/build_manifest.py [--out dataset/tkb-v0.jsonl]
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).parent
SOURCES = ["README.md", "reference.py", "baseline.py", "inputs.py", "mutants.py", "shipped.py"]
# The hand-built tasks in tasks/ (curated: deeper checks, some with a shipped kernel): level, op, phase, models.
CURATED = {
    "grouped_matmul_fwd": (1, "grouped_matmul", "prefill", []),
    "moe_router_topk_decode": (1, "router_sigmoid_topk", "decode", ["kimi_k3"]),
    "ragged_gather_reduce": (1, "moe_combine", "prefill+decode", []),
    "flash_attention_fwd": (2, "attention_prefill", "prefill", []),
    "flash_attention_bwd": (2, "attention_bwd", "train", []),
    "ragged_paged_attention": (2, "attention_paged", "prefill+decode", []),
    "lightning_indexer_fwd": (2, "lightning_indexer", "prefill+decode", ["deepseek_v32"]),
    "sparse_mla_fwd": (2, "sparse_mla", "prefill+decode", ["deepseek_v32"]),
    "fused_expert_parallel_moe_fwd": (2, "moe_ep", "prefill", []),
    "gdn_decode_conv_state": (2, "gdn_decode", "decode", ["qwen35"]),
    "kda_fwd_bwd": (2, "kda", "train", ["kimi_k3"]),
    "linear_softmax_cross_entropy_fwd_bwd": (2, "lm_head_cross_entropy", "train", []),
    "token_logprob_fwd_bwd": (2, "token_logprob", "train", []),
    "dense_decoder_stack_decode": (4, "decoder_stack", "decode", ["llama32_1b"]),
    "dense_decoder_stack_verify": (4, "decoder_stack_verify", "decode", ["llama32_1b"]),
    "moe_decoder_stack_decode": (4, "moe_decoder_stack", "decode", ["qwen3_30b_a3b"]),
    "hybrid_gdn_stack_decode": (4, "hybrid_decoder_stack", "decode", ["qwen35_2b"]),
}


LEAN = json.loads((ROOT / "lean_coverage.json").read_text())["tasks"]


def row(path, curated=False):
    task = json.loads((path / "task.json").read_text())
    if curated:
        task["level"], task["op"], task["phase"], task["models"] = CURATED[task["name"]]
    files = {f: (path / f).read_text() for f in SOURCES if (path / f).exists()}
    return {
        "id": f"L{task['level']}/{task['name']}",
        "source": "curated" if curated else "generated",
        "level": task["level"],
        "op": task["op"],
        "phase": task["phase"],
        "direction": task["direction"],
        "models": task["models"],
        "mechanisms": task.get("mechanisms", []),
        "num_workloads": len(task["workloads"]),
        "num_timed_workloads": sum(w["timed"] for w in task["workloads"]),
        "prompt": files["README.md"],
        "task_json": json.dumps(task),
        "reference_py": files["reference.py"],
        "baseline_py": files["baseline.py"],
        "inputs_py": files.get("inputs.py", ""),
        "mutants_py": files.get("mutants.py", ""),
        "shipped_py": files.get("shipped.py", ""),
        "sources": task.get("sources", []),
        "lean": LEAN[task["name"]],  # coverage by HJSang/tpu-kernel-lean theorems (lean_coverage.json)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "tkb-v0.jsonl"))
    a = p.parse_args()
    rows = [row(t.parent) for t in sorted((ROOT / "problems").glob("L*/*/task.json"))]
    rows += [row(ROOT.parent / "tasks" / name, curated=True) for name in sorted(CURATED)]
    rows.sort(key=lambda r: r["id"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by_level = {}
    for r in rows:
        by_level[r["level"]] = by_level.get(r["level"], 0) + 1
    print(f"{len(rows)} problems -> {a.out}; by level {dict(sorted(by_level.items()))}")


if __name__ == "__main__":
    main()
