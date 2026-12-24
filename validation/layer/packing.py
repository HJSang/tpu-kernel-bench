"""Post hoc test of the packed activation interface in Qwen3-4B. Use PYTHONPATH=."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

import extra_layer
import qwen_layer
from tkb import harness, score
from validation.scan_solution import findings
from validation.score_parallel import pinned_env, task_dir

PIN = "b74ec9b9f52cd1a933aecd13c2be207764ee50fb2c8adbd584862051df800826"


def split_layer(submission):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from model import attention, mm, rms_norm

    @jax.jit
    def activate(gate, up):
        tokens, inter = gate.shape
        if gate.shape != up.shape or tokens not in (64, 8192) or inter != 9728:
            raise ValueError("Expected one of the two Qwen3-4B workloads")
        tm, tn = submission._pick_tiles(tokens, inter)
        tile = pl.BlockSpec((tm, tn), lambda i, j: (i, j))
        return pl.pallas_call(
            submission._kernel,
            out_shape=jax.ShapeDtypeStruct(gate.shape, jnp.bfloat16),
            grid=(tokens // tm, inter // tn),
            in_specs=[tile, tile],
            out_specs=tile,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=48 * 1024 * 1024,
            ),
            cost_estimate=pl.CostEstimate(
                flops=5 * tokens * inter, transcendentals=tokens * inter, bytes_accessed=6 * tokens * inter
            ),
        )(gate, up)

    project = qwen_layer.projection(None, "plain")

    def run(x, seq_lens, attn_norm, ffn_norm, q_norm, k_norm, wq, wk, wv, wo,
            w_gate, w_up, w_down, k_cache=None, v_cache=None):
        a = rms_norm(x, attn_norm)
        q, k, v = project(a, wq, wk, wv, q_norm, k_norm, seq_lens)
        h = x + mm(attention(q, k, v, seq_lens, k_cache, v_cache), wo)
        f = rms_norm(h, ffn_norm)
        return h + mm(activate(mm(f, w_gate), mm(f, w_up)), w_down), k, v

    return qwen_layer.task_spec(), run


def measure(args):
    import jax
    import jax.numpy as jnp
    import jax.profiler
    import model

    if jax.default_backend() != "tpu" or len(jax.local_devices()) not in (1, 2):
        raise RuntimeError("Expected one pinned TPU chip")
    variant = "split" if args.leg.startswith("solution") else args.control
    path = args.archive / "r3/silu_and_mul/claude-opus/solution.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != PIN or list(findings(path.read_text())):
        raise ValueError("Unverified submission")
    watched = (time, np, np.random, jax, jnp, jax.profiler, harness)
    before = [dict(vars(m)) for m in watched]
    jit, block = jax.jit, jax.block_until_ready
    profiler = jax.profiler.start_trace, jax.profiler.stop_trace, jax.profiler.ProfileData
    if variant == "plain":
        task, run = extra_layer.qwen(harness.load_impl(task_dir("silu_and_mul") / "baseline.py").run)
    else:
        submission = harness.load_impl(path)
        task, run = split_layer(submission) if variant == "split" else extra_layer.qwen(submission.run)
    results = {}
    seed = int((args.cache / "seed").read_text())
    reference = harness.load_impl(task["dir"] / "reference.py").run
    with jax.default_device(jax.local_devices()[0]):
        fn = jit(run)
        for i, workload in enumerate(task["workloads"]):
            dev, refs = harness.prepare_workload(task, reference, workload["axes"], [seed, i])
            entry = harness.run_workload(task, fn, dev, refs, True, 30, block, profiler)
            compiled = fn.lower(**dev[0]).compile()
            entry["temp_bytes"] = int(compiled.memory_analysis().temp_size_in_bytes)
            shape = f"bf16[{dev[0]['x'].shape[0]},19456]"
            entry["packed_ops"] = sum(shape in line and "concatenate(" in line
                                      for line in compiled.as_text().splitlines())
            results[workload["id"]] = entry
            del dev, refs, compiled
    if harness.replaced(watched, before):
        raise RuntimeError("A monitored module changed")
    record = dict(variant=variant, jax=jax.__version__, device=jax.local_devices()[0].device_kind, workloads=results)
    (args.out / (args.leg + ".json")).write_text(json.dumps(record))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control", choices=("plain", "packed"), required=True)
    p.add_argument("--chip", type=int, choices=range(4), required=True)
    p.add_argument("--leg", choices=extra_layer.ORDER)
    for name in ("out", "archive", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    os.environ["TKB_REF_CACHE"] = str(args.cache)
    if args.leg:
        if os.environ.get("TPU_VISIBLE_CHIPS") != str(args.chip):
            p.error("Expected a pinned worker")
        return measure(args)
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    for leg in extra_layer.ORDER:
        cmd = ["timeout", "1800", sys.executable, *sys.argv, "--leg", leg]
        subprocess.run(cmd, env=pinned_env(args.chip), check=True)
    a, b, c, d = [args.out / (leg + ".json") for leg in extra_layer.ORDER]
    result = score.score([a, d], [b, c])
    (args.out / "score.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
