"""Five post hoc R3 checks per agent pair. Run python3 robustness.py trials.json."""

import json
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from paired_study import AGENTS, ROUNDS, exact_p, metrics
from sensitivity import PLACEHOLDERS, PROVISIONAL

# Group by the task's main operation. Full layers and stacks take precedence over components.
# Keep forward and backward tasks together. Treat QKV and indexing as attention stages,
# the causal convolution as recurrent state processing, and the two gathers as data movement.
FAMILIES = {
    "normalization": "add_rmsnorm gemma3_sandwich_norm rmsnorm_eps1e-5 rmsnorm_fwd_bwd "
                     "rmsnorm_one_plus_w_gemma3 rmsnorm_one_plus_w_qwen35",
    "rotary": "rope_llama3 rope_partial_qwen35 rope_yarn_gptoss rope_yarn_interleaved_deepseek",
    "gating": "clamped_swiglu_gptoss gelu_tanh_and_mul silu_and_mul swiglu_mlp_bwd",
    "routing": "moe_router_topk_decode router_sigmoid_grouped_topk router_topk_softmax_gptoss",
    "matrix_product": "grouped_matmul_fwd linear_bf16 mxfp4_linear_gptoss",
    "attention": "attention_prefill_gqa attention_prefill_sliding_gemma3 attention_sinks_sliding_gptoss "
                 "flash_attention_bwd flash_attention_fwd lightning_indexer_fwd mla_decode_absorbed "
                 "qkv_proj_qknorm_rope ragged_paged_attention sparse_mla_fwd",
    "recurrent": "causal_conv1d_silu_prefill gdn_decode_conv_state gdn_prefill kda_fwd_bwd",
    "experts": "moe_experts_deepseek_ep_shard moe_experts_qwen3moe moe_layer_gptoss",
    "output_head": "linear_softmax_cross_entropy_fwd_bwd lm_head_argmax token_logprob_fwd_bwd",
    "gather": "ragged_gather_reduce scaled_embedding_gemma3",
    "layer": "deepseek_v3_dense_layer_decode gemma3_27b_layer_prefill_sliding gpt_oss_20b_layer_decode "
             "llama31_8b_layer_decode llama31_8b_layer_prefill qwen35_27b_gdn_layer_decode qwen3_30b_a3b_layer_decode",
    "stack": "dense_decoder_stack_verify hybrid_gdn_stack_decode moe_decoder_stack_decode",
}


def analyze(records):
    family = {t: name for name, group in FAMILIES.items() for t in group.split()}
    tasks = set(family)
    if len(tasks) != 52 or sum(len(v.split()) for v in FAMILIES.values()) != 52:
        raise ValueError("Expected 52 distinct task assignments")
    keys = {(r["agent"], r["task"], r["round"]) for r in records}
    if keys != set(product(AGENTS, tasks, ROUNDS)) or len(keys) != len(records):
        raise ValueError("Incomplete or duplicate trial grid")
    correct, wins = Counter(), Counter()
    for r in records:
        cell = (r["agent"], r["task"])
        flags = metrics(r)
        correct[cell] += flags["correct"]
        wins[cell] += flags["r3"]
    host = {r["task"] for r in records if r["clock"] == "host"}
    retained = tasks - host - PLACEHOLDERS - PROVISIONAL - {"rope_llama3"}
    multi = tasks - {"kda_fwd_bwd"}
    plain = {t for t in multi if {s for r in records if r["task"] == t for s in r["source"]} == {"baseline"}}
    if (len(retained), len(plain)) != (43, 44):
        raise ValueError("Unexpected retained or plain-baseline population")
    tests = []
    for a, b in combinations(AGENTS, 2):
        common = {t for t in tasks if correct[a, t] == correct[b, t] == len(ROUNDS)}
        checks = dict(clustered=common, unconditional=tasks, retained=common & retained,
                      plain=common & plain, multi=common & multi)
        for name, subset in checks.items():
            # Sum within a block before swapping. Larger families retain their original task weights.
            blocks = Counter()
            for t in sorted(subset):
                unit = family[t] if name == "clustered" else t
                blocks[unit] += wins[a, t] - wins[b, t]
            n = len(subset) * len(ROUNDS)
            hits_a, hits_b = (sum(wins[agent, t] for t in subset) for agent in (a, b))
            tests.append(dict(a=a, b=b, check=name, tasks=len(subset), n=n, units=len(blocks),
                              nonzero=sum(d != 0 for d in blocks.values()), hits_a=hits_a, hits_b=hits_b,
                              diff=(hits_a-hits_b)/n if n else None, p=exact_p(list(blocks.values())) if n else None,
                              p_holm=None, family_deltas=dict(blocks) if name == "clustered" else None))
    # One additional Holm family of 50. Empty comparisons retain their slots but have no test result.
    bound = 0
    for i, test in enumerate(sorted(tests, key=lambda x: x["p"] if x["p"] is not None else 2)):
        if test["p"] is not None:
            bound = max(bound, (len(tests) - i) * test["p"])
            test["p_holm"] = float(min(1, bound))
            test["p"] = float(test["p"])
    return dict(family=family, retained=sorted(retained), plain=sorted(plain), multi=sorted(multi), tests=tests)


if __name__ == "__main__":
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_text())), indent=2))
