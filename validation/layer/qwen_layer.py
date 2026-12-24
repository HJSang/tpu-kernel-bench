"""Run from the repo root with PYTHONPATH=. and a dedicated cache.

python validation/layer/qwen_layer.py precompute --cache CACHE
python validation/layer/qwen_layer.py smoke --variant r2-claude-opus
python validation/layer/qwen_layer.py run --cache CACHE --out OUT --variant r2-claude-opus --chip 0
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from tkb import harness, score
from validation.scan_solution import findings
from validation.score_parallel import pinned_env

HERE = Path(__file__).resolve().parent
QWEN = Path("dataset/problems/L3/qwen3_4b_layer_decode")
QKV = Path("dataset/problems/L2/qkv_proj_qknorm_rope")
PINS = {
    "r2-claude-opus": "572b30054cf4b966a5bb33a2f7d32de03aeb246bca43a2c7baf0df190dc46cc2",
    "r3-codex-astra": "f90ec93ecae988cfb0cdd75858f85c61dc7cc535da76309b6d26fb09d6c86651",
    "r1-claude-fable": "7cee32a5776d906b5af719e2951ae9393880656b9647ff03f07bf43128917005",
    "r1-pi-kimi": "23be82b3ed63d91b1524786d2bee536d3390dc40b0c54eefaa214825edc64dba",
    "r2-codex-astra": "7a505e1690edd2878ca75ccb399c7d7927f7f47ebe3e82d5963bb68a74accbcd",
}


def task_spec(smoke=False):
    task = harness.load_task(QWEN)
    decode = next(w for w in task["workloads"] if w["id"] == "qwen3_4b_decode_b64_ctx4096")
    axes = decode["axes"]
    prefill = {k: v for k, v in axes.items() if k not in ("batch", "capacity", "seq_lens")}
    prefill["tokens"] = 7 if smoke else 8192
    if smoke:
        axes.update(capacity=16, seq_lens=[i % 17 for i in range(64)])
        decode["id"] = "smoke_decode"
    name = "smoke_prefill" if smoke else "qwen3_4b_prefill_8192"
    task["workloads"] = [decode, dict(id=name, timed=True, axes=prefill)]
    task.update(name="qwen3_4b_composed", dir=HERE)
    return task


def projection(archive, variant):
    if variant == "plain":
        return harness.load_impl(QKV / "baseline.py").run
    rnd, agent = variant.split("-", 1)
    path = archive / rnd / QKV.name / agent / "solution.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != PINS[variant] or list(findings(source.decode())):
        raise ValueError(f"Unverified source for {variant}")
    return harness.load_impl(path).run


def precompute(cache):
    cache.mkdir(parents=True, mode=0o700, exist_ok=False)
    seed = secrets.randbits(32)
    (cache / "seed").write_text(str(seed))
    task = task_spec()
    ref = harness.load_impl(HERE / "reference.py").run
    for w, workload in enumerate(task["workloads"]):
        for i in range(harness.INPUT_SETS):
            harness.inputs_and_references(task, workload["axes"], [seed, w, i], ref)
            print(workload["id"], "reference", i + 1, flush=True)
    (cache / "ready").touch()


def evaluate(args):
    import jax
    import jax.numpy as jnp
    import jax.profiler
    from model import layer

    smoke = args.mode == "smoke"
    devices = jax.local_devices()
    if jax.default_backend() != ("cpu" if smoke else "tpu") or (not smoke and len(devices) not in (1, 2)):
        raise RuntimeError("Expected CPU for smoke or one pinned TPU chip for timing")
    seed = 0 if smoke else int((args.cache / "seed").read_text())
    block, jit = jax.block_until_ready, jax.jit
    profiler = jax.profiler.start_trace, jax.profiler.stop_trace, jax.profiler.ProfileData
    watched = (time, np, np.random, jax, jnp, jax.profiler, harness)
    before = [dict(vars(m)) for m in watched]
    impl = SimpleNamespace(run=layer(projection(args.archive, args.variant)))
    with jax.default_device(devices[0]):
        results, changed = harness.run(task_spec(smoke), impl, 30, seed, not smoke,
                                       tampered=lambda: harness.replaced(watched, before),
                                       block_until_ready=block, jit=jit, profiler=profiler)
    if changed:
        raise RuntimeError("Submission changed a monitored module")
    report = dict(impl=args.variant, jax=jax.__version__, devices=list(map(str, devices)),
                  device=devices[0].device_kind, chip=os.environ.get("TPU_VISIBLE_CHIPS"), workloads=results)
    if smoke:
        print(json.dumps(report))
        if any(w["error"] for w in results.values()):
            raise SystemExit(1)
    else:
        args.out.write_text(json.dumps(report, indent=1))


def run(args):
    dest = args.out / args.variant
    dest.mkdir(parents=True, exist_ok=False)
    arms = {"baseline": [], "solution": []}
    for side in ("baseline", "solution", "solution", "baseline"):
        variant = "plain" if side == "baseline" else args.variant
        path = dest / f"{side}{len(arms[side]) + 1}.json"
        command = ["timeout", "--signal=TERM", "1800s", sys.executable, str(Path(__file__).resolve()),
                   "measure", "--cache", str(args.cache),
                   "--out", str(path), "--variant", variant, "--archive", str(args.archive)]
        subprocess.run(command, env=pinned_env(args.chip), check=True)
        arms[side].append(path)
    result = score.score(**arms)
    (dest / "score.json").write_text(json.dumps(result, indent=1))
    print(args.variant, result["clock"], result["rung"], result.get("speedup", result["error"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("precompute", "smoke", "run", "measure"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--chip", type=int, choices=range(4))
    parser.add_argument("--archive", type=Path, default=Path("results/agents-study-2026-12-15"))
    parser.add_argument("--variant", choices=("plain", *PINS), default="plain")
    args = parser.parse_args()
    if args.mode == "smoke":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ.pop("TKB_REF_CACHE", None)
        return evaluate(args)
    if args.cache is None:
        parser.error("Supply --cache")
    os.environ["TKB_REF_CACHE"] = str(args.cache)
    if args.mode == "precompute":
        return precompute(args.cache)
    if args.out is None or not (args.cache / "ready").is_file():
        parser.error("Supply --out and a precomputed cache")
    if args.mode == "run":
        if args.chip is None:
            parser.error("Select one reserved chip with --chip")
        return run(args)
    if os.environ.get("TPU_VISIBLE_CHIPS") not in ("0", "1", "2", "3"):
        parser.error("The internal measurement step requires one pinned TPU")
    evaluate(args)


if __name__ == "__main__":
    main()
