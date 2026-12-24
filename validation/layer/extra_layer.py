"""Post hoc whole-layer tests. Run from the repository root with PYTHONPATH=."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import FunctionType, SimpleNamespace

import numpy as np

from tkb import harness, score
from validation.scan_solution import findings
from validation.score_parallel import pinned_env, task_dir
import qwen_layer

CASES = {"gemma": (585, 597), "qwen": (722,)}
ORDER = ("baseline1", "solution1", "solution2", "baseline2")


def substitute(args):
    name = "silu_and_mul" if args.model == "qwen" else "rmsnorm_one_plus_w_gemma3"
    if args.leg.startswith("baseline") or not args.trial:
        path = task_dir(name) / "baseline.py"
    else:
        row, = [r for r in json.loads(args.manifest.read_text()) if r["id"] == args.trial]
        if row["task"] != name:
            raise ValueError("Unexpected task")
        path = args.archive / f"r{row['round']}" / name / row["agent"] / "solution.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["solution_sha256"] or list(findings(path.read_text())):
            raise ValueError("Submission changed or failed the static check")
    return harness.load_impl(path).run


def gemma(norm):
    path = task_dir("gemma3_27b_layer_prefill_sliding")
    base = harness.load_impl(path / "baseline.py")

    def apply(x, weight):
        if x.ndim != 3 or x.shape[1] not in (4096, 8192):
            return base.rms(x, weight)
        if x.shape[-1] != 5376:
            raise ValueError("Expected Gemma residual width")
        return norm(x=x.reshape(-1, 5376), weight=weight).reshape(x.shape)

    fn = FunctionType(base.run.__code__, base.run.__globals__ | {"rms": apply})
    return harness.load_task(path), fn


def qwen(activate):
    import jax.numpy as jnp
    from model import attention, mm, rms_norm

    project = qwen_layer.projection(None, "plain")

    def run(x, seq_lens, attn_norm, ffn_norm, q_norm, k_norm, wq, wk, wv, wo,
            w_gate, w_up, w_down, k_cache=None, v_cache=None):
        a = rms_norm(x, attn_norm)
        q, k, v = project(a, wq, wk, wv, q_norm, k_norm, seq_lens)
        h = x + mm(attention(q, k, v, seq_lens, k_cache, v_cache), wo)
        f = rms_norm(h, ffn_norm)
        packed = jnp.concatenate((mm(f, w_gate), mm(f, w_up)), axis=-1)
        return h + mm(activate(gate_up=packed), w_down), k, v

    return qwen_layer.task_spec(), run


def measure(args):
    import jax
    import jax.numpy as jnp
    import jax.profiler
    from model import attention

    devices = jax.local_devices()
    if jax.default_backend() != "tpu" or len(devices) not in (1, 2):
        raise RuntimeError("Expected one pinned TPU chip")
    watched = (time, np, np.random, jax, jnp, jax.profiler, harness)
    before = [dict(vars(m)) for m in watched]
    block, jit = jax.block_until_ready, jax.jit
    profiler = jax.profiler.start_trace, jax.profiler.stop_trace, jax.profiler.ProfileData
    task, run = (gemma if args.model == "gemma" else qwen)(substitute(args))
    seed = int(args.seed_file.read_text())
    with jax.default_device(devices[0]):
        workloads, changed = harness.run(task, SimpleNamespace(run=run), 30, seed, True,
                                          tampered=lambda: harness.replaced(watched, before),
                                          block_until_ready=block, jit=jit, profiler=profiler)
    if changed:
        raise RuntimeError("A monitored module changed")
    record = dict(model=args.model, trial=args.trial, leg=args.leg, jax=jax.__version__,
                  device=devices[0].device_kind, workloads=workloads)
    (args.out / (args.leg + ".json")).write_text(json.dumps(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CASES, required=True)
    parser.add_argument("--trial", type=int, required=True, help="Zero for plain A/A")
    parser.add_argument("--chip", type=int, choices=range(4), required=True)
    parser.add_argument("--leg", choices=ORDER)
    for flag in ("manifest", "archive", "seed-file", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if args.trial and args.trial not in CASES[args.model]:
        parser.error("Unexpected model and trial pairing")
    if args.leg:
        if os.environ.get("TPU_VISIBLE_CHIPS") != str(args.chip):
            parser.error("Internal measurement requires a pinned worker")
        return measure(args)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for leg in ORDER:
        cmd = ["timeout", "1800", sys.executable, *sys.argv, "--leg", leg]
        subprocess.run(cmd, env=pinned_env(args.chip), check=True)
    runs = [args.out / (leg + ".json") for leg in ORDER]
    result = score.score([runs[0], runs[3]], runs[1:3])
    (args.out / "score.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
