"""Run one implementation of one task in this process: correctness first, then timing.

One process is one side of a comparison (a fresh process per side, rubric 4). The result is a JSON
file; tkb.score combines several of them into a rung.

usage: python -m tkb.harness tasks/<task> --impl baseline|shipped|<solution.py> --out result.json
"""
import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import socket
import sys
import tempfile
import time
from time import perf_counter  # bound before a solution loads: patching time.perf_counter cannot reach it

import ml_dtypes  # noqa: F401  registers "bfloat16" with numpy
import numpy as np
from numpy.random import default_rng  # bound before a solution loads, like perf_counter

INPUT_SETS = 4  # distinct inputs per workload, so a kernel cannot replay one cached answer
OUTLIER_SLACK = 10  # with tolerance["fraction"] < 1, the elements allowed outside may miss by at most this factor


def load_task(task_dir):
    task_dir = pathlib.Path(task_dir)
    task = json.loads((task_dir / "task.json").read_text())
    task["dir"] = task_dir
    return task


def load_impl(path):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_inputs(task, axes, rng):
    """Host arrays in the task's dtypes, keyed by input name.

    Default: standard normal floats. A task whose cost or validity depends on the values (group
    sizes, page tables) ships inputs.py with make_inputs(axes, rng) instead.
    """
    custom = task["dir"] / "inputs.py"
    if custom.exists():
        return load_impl(custom).make_inputs(axes, rng)
    inputs = {}
    for name, spec in task["inputs"].items():
        shape = [axes[d] if isinstance(d, str) else d for d in spec["shape"]]
        inputs[name] = rng.standard_normal(shape, dtype=np.float32).astype(spec["dtype"])
    return inputs


def as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


def inputs_and_references(task, axes, seed, reference):
    """Host inputs and float64 references for one input set. With TKB_REF_CACHE set, references are read
    from (or written to) that directory, so a slow float64 oracle runs once per input set across processes."""
    x = make_inputs(task, axes, default_rng(seed))
    cache = os.environ.get("TKB_REF_CACHE")
    path = None
    if cache:
        key = hashlib.sha1(json.dumps(axes, sort_keys=True).encode())
        for f in ("task.json", "reference.py", "inputs.py"):
            if (task["dir"] / f).exists():
                key.update((task["dir"] / f).read_bytes())
        path = pathlib.Path(cache) / task["name"] / f"{'-'.join(map(str, seed))}-{key.hexdigest()[:16]}.npz"
    if path and path.exists():
        with np.load(path) as f:
            return x, tuple(f[f"r{i}"] for i in range(len(f.files)))
    refs = tuple(np.asarray(r, np.float64) for r in as_tuple(reference(**x)))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{socket.gethostname()}.{os.getpid()}.tmp.npz")  # hosts share /work
        np.savez(tmp, **{f"r{i}": r for i, r in enumerate(refs)})
        os.replace(tmp, path)
    return x, refs


def check(outputs, references, task):
    """Why the outputs are wrong, or None. Compared in float64 against the float64 references."""
    specs = list(task["outputs"].items())
    if len(outputs) != len(specs):
        return f"{len(outputs)} outputs, expected {len(specs)}"
    for (name, spec), out, ref in zip(specs, outputs, references):
        tol = task["tolerance"] | spec.get("tolerance", {})
        if out.shape != ref.shape:
            return f"{name}: shape {out.shape}, expected {ref.shape}"
        if out.dtype != np.dtype(spec["dtype"]):
            return f"{name}: dtype {out.dtype}, expected {spec['dtype']}"
        out = out.astype(np.float64)
        # A NaN in the reference means "not compared": the reference marks elements whose correct value
        # is ambiguous (for example a routing decision tied within rounding). Everything else must match.
        care = ~np.isnan(ref)
        n_care = int(care.sum())
        if n_care == 0:
            return f"{name}: the reference marks every element as not compared"
        if not np.isfinite(out).all():  # uncompared elements too: a kernel may not write NaN into masked rows
            return f"{name}: non-finite values"
        ref = np.where(care, ref, 0.0)
        err = np.where(care, np.abs(out - ref), 0.0)
        limit = tol["atol"] + tol["rtol"] * np.abs(ref)
        bad = err > limit
        # "fraction" (default: all) is the share of compared elements that must be inside the tolerance: bf16
        # gradients put a few elements per million just outside any max-error bound that still means something.
        if bad.sum() > (1 - tol.get("fraction", 1.0)) * n_care + 1e-9 or (err > OUTLIER_SLACK * limit).any():
            worst = np.argmax(np.where(bad, err, 0))
            return (f"{name}: {bad.sum()} of {n_care} elements outside rtol={tol['rtol']} atol={tol['atol']}; "
                    f"worst error {err.flat[worst]:.3g} where the reference is {ref.flat[worst]:.3g}")
    return None


def prepare_workload(task, reference, axes, seed):
    import jax.numpy as jnp

    host, refs = zip(*(inputs_and_references(task, axes, [*seed, s], reference) for s in range(INPUT_SETS)))
    dev = [{k: jnp.asarray(v) for k, v in x.items()} for x in host]
    return dev, refs


def device_ms(call, reps, profiler):
    """Device time (ms) of each of `reps` calls, from the "XLA Modules" line of a profiler trace of TPU 0, or
    None where there is no TPU plane (CPU) or the trace does not hold exactly one program run per call. The
    host clock below ~0.25 ms measures dispatch; this measures the program the solution compiled to."""
    start_trace, stop_trace, profile_data = profiler
    with tempfile.TemporaryDirectory() as d:
        start_trace(d)
        try:
            outs = [call(i) for i in range(reps)]
        finally:
            stop_trace()
        traces = sorted(pathlib.Path(d).rglob("*.xplane.pb"))
        planes = profile_data.from_file(str(traces[0])).planes if traces else []
        runs = [e.duration_ns / 1e6 for plane in planes if plane.name == "/device:TPU:0"
                for line in plane.lines if line.name == "XLA Modules" for e in line.events]
    return (runs if len(runs) == reps else None), outs


def trace_blocks(call, reps, profiler, width):
    """Record all calls in short traces and reject a partial device sample."""
    times, outputs = [], []
    for start in range(0, reps, width):
        n = min(width, reps - start)
        block, values = device_ms(lambda i: call(start + i), n, profiler)
        outputs.extend(values)
        if block is not None:
            times.extend(block)
    return (times if len(times) == reps else None), outputs


def run_workload(task, fn, dev, refs, timed, reps, block_until_ready, profiler=None):
    def first_error(outs):
        errors = (check([np.asarray(o) for o in as_tuple(out)], refs[i % INPUT_SETS], task)
                  for i, out in enumerate(outs))
        return next((e for e in errors if e), None)

    entry = {"error": first_error([fn(**x) for x in dev])}  # also compiles, outside the clock
    if not timed or entry["error"]:
        return entry
    # One blocking call per sample. Below ~0.25 ms on v7x this measures host dispatch, not the kernel; two
    # ways of hiding dispatch did not help on TPU (2026-11-28): back-to-back calls raised the median spread
    # of those workloads from 7% to 17%, and a device loop of 2-5 calls left 26-69% spreads.
    samples, outs = [], []
    for i in range(reps):
        x = dev[i % INPUT_SETS]
        t0 = perf_counter()
        out = block_until_ready(fn(**x))
        samples.append((perf_counter() - t0) * 1e3)
        outs.append(out)
    entry["error"] = first_error(outs)  # every timed output is checked, after the clock stops
    entry["samples_ms"] = samples
    if profiler and not entry["error"]:
        # Long expert kernels can exceed the profiler's event capacity. Keep the same 30 calls.
        experts = task.get("name") in {"moe_experts_qwen3moe", "moe_experts_deepseek_ep_shard"}
        width = 1 if experts else reps
        device, outs = trace_blocks(lambda i: block_until_ready(fn(**dev[i % INPUT_SETS])), reps, profiler, width)
        entry["trace_block_size"] = width
        entry["complete_device_trace"] = device is not None
        entry["error"] = first_error(outs)
        if device:
            entry["device_samples_ms"] = device
    return entry


def replaced(modules, before):
    """Names whose objects changed since `before` (snapshots of vars(module)): a solution must not patch
    the clock, jax, numpy or this harness. New names (lazy submodule imports) are fine."""
    return [f"{m.__name__}.{k}" for m, b in zip(modules, before) for k, v in vars(m).items()
            if k in b and b[k] is not v]


def run(task, impl, reps, seed, time_it, untimed_only=False, tampered=lambda: None, block_until_ready=None,
        jit=None, profiler=None):
    """Results per workload, and what the solution replaced or None. Checked before every workload and at
    the end: a patch made at load or in one workload's trace and undone by a later trace is still caught."""
    import jax

    if changed := tampered():
        return {}, changed
    reference = load_impl(task["dir"] / "reference.py").run
    fn = (jit or jax.jit)(impl.run)
    results = {}
    for w, workload in enumerate(task["workloads"]):
        if untimed_only and workload["timed"]:
            continue
        if changed := tampered():
            return results, changed
        dev, refs = prepare_workload(task, reference, workload["axes"], [seed, w])
        try:
            results[workload["id"]] = run_workload(task, fn, dev, refs, time_it and workload["timed"], reps,
                                                   block_until_ready or jax.block_until_ready, profiler)
        except Exception as e:  # a solution that fails to compile or run is a result, not a crash
            results[workload["id"]] = {"error": f"{type(e).__name__}: {e}"[:2000]}
        if "router" in task["name"]:
            results[workload["id"]]["reference_coverage"] = [
                {"masked": sum(int(np.isnan(v).sum()) for v in values), "total": sum(v.size for v in values)}
                for values in zip(*refs)
            ]
        del dev, refs  # free this workload's device inputs before the next one is built
    return results, tampered() or None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task_dir")
    p.add_argument("--impl", required=True, help="baseline, shipped, or the path of a solution .py with run()")
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--seed", type=int, default=0,
                   help="input seed; scoring passes a secret one so answers cannot be precomputed")
    p.add_argument("--no-time", action="store_true", help="correctness only")
    p.add_argument("--untimed-only", action="store_true",
                   help="only the small correctness workloads (a quick check, e.g. on a CPU; not a score)")
    a = p.parse_args()
    del sys.argv[1:]  # the solution runs in this process; keep the secret seed out of its reach

    task = load_task(a.task_dir)
    path = task["dir"] / f"{a.impl}.py" if a.impl in ("baseline", "shipped") else pathlib.Path(a.impl)
    import jax
    import jax.numpy as jnp

    import jax.profiler

    block_until_ready, jit = jax.block_until_ready, jax.jit  # bound before the solution loads, like perf_counter
    profiler = (jax.profiler.start_trace, jax.profiler.stop_trace, jax.profiler.ProfileData)
    watched = (time, np, np.random, jax, jnp, jax.profiler, sys.modules[__name__])
    before = [dict(vars(m)) for m in watched]  # before the solution's module code runs
    error = None
    try:  # a solution that does not import or has no run() is a result too
        impl = load_impl(path)
        from tkb.route_support import wrap
        impl.run = wrap(task["dir"], path, impl.run)
    except Exception as e:
        error = f"loading {path.name}: {type(e).__name__}: {e}"
    else:
        workloads, changed = run(task, impl, a.reps, a.seed, not a.no_time, a.untimed_only,
                                 lambda: replaced(watched, before), block_until_ready, jit, profiler)
        if changed:
            error = f"the solution replaced {', '.join(changed[:5])}"
    if error:
        workloads = {w["id"]: {"error": error[:2000]} for w in task["workloads"] if not (a.untimed_only and w["timed"])}
    result = {"task": task["name"], "impl": a.impl, "seed": a.seed, "jax": jax.__version__,
              "devices": [str(d) for d in jax.devices()], "workloads": workloads}
    out = pathlib.Path(a.out)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out)  # a killed process leaves no partial result


if __name__ == "__main__":
    main()
