"""Capture the XLA prefill timeline for one layer variant on a pinned chip."""
import hashlib
import json
import os
from pathlib import Path
import sys

import packing as p

variant, slot, root, inputs, output = sys.argv[1:]
chip = int(slot)
if "TKB_DIAGNOSTIC_CHILD" not in os.environ:
    env = p.pinned_env(chip)
    env.update(TKB_DIAGNOSTIC_CHILD="1", TKB_REF_CACHE=inputs)
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

import jax
import jax.profiler
import model

out = Path(output)
out.mkdir(mode=0o700)
if jax.default_backend() != "tpu" or os.environ.get("TPU_VISIBLE_CHIPS") != slot:
    raise RuntimeError("Expected a pinned TPU chip")
path = Path(root) / "r3/silu_and_mul/claude-opus/solution.py"
if hashlib.sha256(path.read_bytes()).hexdigest() != p.PIN or list(p.findings(path.read_text())):
    raise ValueError("Unexpected submission")
if variant == "plain":
    path = p.task_dir("silu_and_mul") / "baseline.py"
module = p.harness.load_impl(path)
if variant == "split":
    task, run = p.split_layer(module)
elif variant in ("packed", "plain"):
    task, run = p.extra_layer.qwen(module.run)
else:
    raise ValueError(variant)
reference = p.harness.load_impl(task["dir"] / "reference.py").run
seed = int((Path(inputs) / "seed").read_text())
axes = task["workloads"][1]["axes"]
with jax.default_device(jax.local_devices()[0]):
    dev, refs = p.harness.prepare_workload(task, reference, axes, [seed, 1])
    fn = jax.jit(run)
    warm = p.harness.run_workload(task, fn, dev, refs, True, 4, jax.block_until_ready)
    if warm["error"]:
        raise RuntimeError(warm["error"])
    compiled = fn.lower(**dev[0]).compile()
    (out / "hlo.txt").write_text(compiled.as_text())
    with jax.profiler.trace(str(out)):
        results = [jax.block_until_ready(fn(**dev[i % len(dev)])) for i in range(30)]
    for i, result in enumerate(results):
        error = p.harness.check([p.np.asarray(x) for x in p.harness.as_tuple(result)], refs[i % len(refs)], task)
        if error:
            raise RuntimeError(error)
    (out / "checked.json").write_text(json.dumps(dict(variant=variant, calls=len(results))))
