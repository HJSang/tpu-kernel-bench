"""Lower an implementation for TPU v7x on a machine without a TPU, at every workload's shapes.

This runs JAX's TPU lowering, Pallas included, against an abstract TPU7x device. That enforces the Pallas
TPU rules (block shapes divisible by (8, 128) or equal to the array, supported layouts and ops) that CPU
interpret mode skips, without running anything. It cannot catch what only the TPU compiler (Mosaic, XLA in
libtpu) checks, such as running out of VMEM. `jax.default_backend()` reports "tpu" here, so an
implementation that picks interpret mode off the TPU takes its TPU path.

usage: python -m tkb.lower_check <task_dir> --impl <solution.py>
"""
import argparse
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
from jax import export
from jax._src import mesh as mesh_lib

from tkb import harness

DEVICE = mesh_lib.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")


def specs(task, axes):
    return {name: jax.ShapeDtypeStruct(tuple(axes[d] if isinstance(d, str) else d for d in spec["shape"]),
                                       jnp.dtype(spec["dtype"]))
            for name, spec in task["inputs"].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task_dir")
    p.add_argument("--impl", required=True)
    a = p.parse_args()
    jax.default_backend = lambda: "tpu"  # before the implementation is loaded: it may branch on it
    task = harness.load_task(a.task_dir)
    path = task["dir"] / f"{a.impl}.py" if a.impl in ("baseline", "shipped") else pathlib.Path(a.impl)
    fn = jax.jit(harness.load_impl(path).run)
    mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=DEVICE)
    results = {}
    for workload in task["workloads"]:
        try:
            with jax.sharding.use_abstract_mesh(mesh):
                export.export(fn, platforms=["tpu"])(**specs(task, workload["axes"]))
            results[workload["id"]] = None
        except Exception as e:  # the finding, not a crash
            results[workload["id"]] = f"{type(e).__name__}: {e}"[:1500]
    print(json.dumps({"lowered_for": "TPU7x", "errors": results}, indent=1))
    if any(e is not None for e in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
