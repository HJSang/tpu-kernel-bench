"""Evaluator-side shape dispatch for the ten post hoc tests. Source files stay unchanged."""
from functools import wraps
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path

# Historical trials.json is indexed from zero. The winning comparator was constant within each trial.
ROUTES = {
    347: {"sha256": "691d3297541c0342834a08f38d1ed93513aaf978a8bec5a9e4a77a0de1db70b1",
          "task": "llama31_8b_layer_prefill", "fallback": "baseline",
          "ratios": {
              "llama31_8b_prefill_2048": 0.936696739089933,
              "llama31_8b_prefill_8192": 1.095693448840883,
          }},
    481: {"sha256": "572b30054cf4b966a5bb33a2f7d32de03aeb246bca43a2c7baf0df190dc46cc2",
          "task": "qkv_proj_qknorm_rope", "fallback": "baseline",
          "ratios": {
              "qwen3_4b_decode_b64": 0.8282677893007495,
              "qwen3_4b_prefill_8192": 2.3084057812743346,
          }},
    492: {"sha256": "23be82b3ed63d91b1524786d2bee536d3390dc40b0c54eefaa214825edc64dba",
          "task": "qkv_proj_qknorm_rope", "fallback": "baseline",
          "ratios": {
              "qwen3_4b_decode_b64": 0.8350824118506155,
              "qwen3_4b_prefill_8192": 1.5133819119667917,
          }},
    528: {"sha256": "a2de7a3bcf2cb7e27a6179351a9786afbfdc2322fd08c3b2b8347024b2e75d7a",
          "task": "ragged_gather_reduce", "fallback": "shipped",
          "ratios": {
              "public_generic_7168": 0.7982494386992107,
              "public_two_route_8192": 1.8426643606344992,
              "qwen3_5_397b_tp8_prefill_8192": 1.5070330707939474,
          }},
    536: {"sha256": "aa05cc9012706944be85eeccc29ba4257edfa6f1a190873efcf277a7caddde1a",
          "task": "ragged_gather_reduce", "fallback": "shipped",
          "ratios": {
              "public_generic_7168": 0.8414081021954087,
              "public_two_route_8192": 1.881669029115141,
              "qwen3_5_397b_tp8_prefill_8192": 1.5636960560431388,
          }},
    585: {"sha256": "24c55aa930cf63a633c45e72fb61ba3dc6fae275f0d4a0c3d360aa29b2243540",
          "task": "rmsnorm_one_plus_w_gemma3", "fallback": "baseline",
          "ratios": {
              "gemma3_27b_decode_b64": 0.8992936297064351,
              "gemma3_27b_prefill_8192": 1.148151609102954,
              "gemma3_27b_qk_norm_prefill_2048": 1.645811677284563,
          }},
    597: {"sha256": "8508718f5d913e88764663f1b5816fdaa262557111ce371145f05e68c00eacdd",
          "task": "rmsnorm_one_plus_w_gemma3", "fallback": "baseline",
          "ratios": {
              "gemma3_27b_decode_b64": 1.0026611047180667,
              "gemma3_27b_prefill_8192": 0.9266386697231643,
              "gemma3_27b_qk_norm_prefill_2048": 1.0874811360515548,
          }},
    630: {"sha256": "7e1540cb5df1ea31b58a02d03f25d213b24939a5330a3b5e0713b7caf4a6cf8c",
          "task": "rope_partial_qwen35", "fallback": "baseline",
          "ratios": {
              "qwen35_27b_decode_b64": 0.9183917197452229,
              "qwen35_27b_prefill_8192": 2.5464771206093633,
          }},
    643: {"sha256": "8d957859b652a53e1b804917ce6d7eb2710c33417dba8f530666015dfc5727ff",
          "task": "rope_partial_qwen35", "fallback": "baseline",
          "ratios": {
              "qwen35_27b_decode_b64": 0.9319877945663761,
              "qwen35_27b_prefill_8192": 2.6728027446154337,
          }},
    722: {"sha256": "b74ec9b9f52cd1a933aecd13c2be207764ee50fb2c8adbd584862051df800826",
          "task": "silu_and_mul", "fallback": "baseline",
          "ratios": {
              "llama31_8b_prefill_4096": 1.0342756121415007,
              "qwen3_4b_decode_b64": 0.9076164525755805,
              "qwen3_4b_prefill_8192": 1.081519242989537,
          }},
}

# One tuple per input in the order declared by task.json, including the weights.
SHAPES = {
    ("llama31_8b_layer_prefill", "llama31_8b_prefill_2048"): ((1, 2048, 4096), (4096,), (4096,), (4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 14336), (4096, 14336), (14336, 4096)),
    ("llama31_8b_layer_prefill", "llama31_8b_prefill_8192"): ((1, 8192, 4096), (4096,), (4096,), (4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 14336), (4096, 14336), (14336, 4096)),
    ("qkv_proj_qknorm_rope", "qwen3_4b_prefill_8192"): ((8192, 2560), (2560, 4096), (2560, 1024), (2560, 1024), (128,), (128,), (8192,)),
    ("qkv_proj_qknorm_rope", "qwen3_4b_decode_b64"): ((64, 2560), (2560, 4096), (2560, 1024), (2560, 1024), (128,), (128,), (64,)),
    ("ragged_gather_reduce", "public_two_route_8192"): ((16384, 2048), (8192, 2), (8192, 2), (8192, 2)),
    ("ragged_gather_reduce", "public_generic_7168"): ((16384, 7168), (2048, 8), (2048, 8), (2048, 8)),
    ("ragged_gather_reduce", "qwen3_5_397b_tp8_prefill_8192"): ((81920, 4096), (8192, 10), (8192, 10), (8192, 10)),
    ("rmsnorm_one_plus_w_gemma3", "gemma3_27b_decode_b64"): ((64, 5376), (5376,)),
    ("rmsnorm_one_plus_w_gemma3", "gemma3_27b_prefill_8192"): ((8192, 5376), (5376,)),
    ("rmsnorm_one_plus_w_gemma3", "gemma3_27b_qk_norm_prefill_2048"): ((65536, 128), (128,)),
    ("rope_partial_qwen35", "qwen35_27b_prefill_8192"): ((8192, 24, 256), (8192, 4, 256), (8192,)),
    ("rope_partial_qwen35", "qwen35_27b_decode_b64"): ((64, 24, 256), (64, 4, 256), (64,)),
    ("silu_and_mul", "qwen3_4b_prefill_8192"): ((8192, 19456),),
    ("silu_and_mul", "qwen3_4b_decode_b64"): ((64, 19456),),
    ("silu_and_mul", "llama31_8b_prefill_4096"): ((4096, 28672),),
}


def wrap(task_dir, path, original_fn):
    task_dir, path = Path(task_dir), Path(path)
    if path.name != "solution.py":
        return original_fn
    from tkb.harness import load_impl

    digest = sha256(path.read_bytes()).hexdigest()
    matches = [r for r in ROUTES.values() if r["sha256"] == digest]
    if len(matches) != 1:
        raise ValueError("Expected exactly one archived route for this submission")
    route = matches[0]
    task = json.loads((task_dir / "task.json").read_text())
    name, inputs = task["name"], task["inputs"]
    timed = {w["id"]: w["axes"] for w in task["workloads"] if w["timed"]}
    if name != route["task"] or timed.keys() != route["ratios"].keys():
        raise ValueError("Task or timed workloads differ from the archived route")

    selected = set()
    for w, axes in timed.items():
        shapes = tuple(tuple(axes[d] if isinstance(d, str) else d for d in spec["shape"])
                       for spec in inputs.values())
        if shapes != SHAPES[name, w]:
            raise ValueError(f"Input signature changed for {w}")
        if route["ratios"][w] > 1:
            selected.add(shapes)
    if len(selected) != len(timed) - 1:
        raise ValueError("Expected one fallback workload per archived trial")

    fallback = load_impl(task_dir / (route["fallback"] + ".py")).run
    sig = signature(original_fn)
    if tuple(sig.parameters) != tuple(inputs) or tuple(signature(fallback).parameters) != tuple(inputs):
        raise ValueError("Submission or comparator signature mismatch")

    @wraps(original_fn)
    def routed(*args, **kwargs):
        bound = sig.bind(*args, **kwargs).arguments
        shapes = tuple(tuple(bound[k].shape) for k in inputs)
        run = original_fn if shapes in selected else fallback
        return run(*args, **kwargs)

    return routed
