"""Measure each output's error against the float64 reference, for tolerance calibration.

Changes no tolerance and times nothing. For every implementation, workload and input set it records,
per output: the reference size, the worst absolute error, and the error as a multiple of the current
tolerance bound (above 1 means outside). Exact (integer) outputs record the mismatch count.

usage: python validation/calibrate_errors.py tasks/<task> --impl baseline shipped --out errors.json
"""
import argparse
import json
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from tkb import harness


def _finite(x):
    v = float(x)
    return v if math.isfinite(v) else None


def output_errors(task, outputs, references):
    rows = {}
    for (name, spec), out, ref in zip(task["outputs"].items(), outputs, references):
        tol = task["tolerance"] | spec.get("tolerance", {})
        care = ~np.isnan(ref)  # NaN in the reference = not compared (see harness.check)
        out = np.asarray(out).astype(np.float64)[care]
        ref = ref[care]
        err = np.abs(out - ref)
        limit = tol["atol"] + tol["rtol"] * np.abs(ref)
        ratio = np.divide(err, limit, out=np.where(err > 0, np.inf, 0.0), where=limit > 0)
        rows[name] = {
            "not_compared": int((~care).sum()),
            "ref_rms": _finite(np.sqrt(np.mean(ref ** 2))),
            "max_abs_err": _finite(err.max()),
            "p999_abs_err": _finite(np.quantile(err, 0.999)),
            "worst_ratio_to_tolerance": _finite(ratio.max()),
            "fraction_outside": _finite((ratio > 1).mean()),
            "mismatches": int((err > 0).sum()),
        }
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task_dir")
    p.add_argument("--impl", nargs="+", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    task = harness.load_task(a.task_dir)
    impls = a.impl if a.impl is not None else (
        ["baseline", "shipped"] if (task["dir"] / "shipped.py").exists() else ["baseline"]
    )
    reference = harness.load_impl(task["dir"] / "reference.py").run
    records = []
    for impl in impls:
        fn = jax.jit(harness.load_impl(task["dir"] / f"{impl}.py").run)
        for w, workload in enumerate(task["workloads"]):
            for s in range(harness.INPUT_SETS):  # the same inputs the harness checks
                record = {"impl": impl, "workload": workload["id"], "input_set": s}
                try:
                    x, refs = harness.inputs_and_references(task, workload["axes"], [0, w, s], reference)
                    outs = harness.as_tuple(fn(**{k: jnp.asarray(v) for k, v in x.items()}))
                    record["outputs"] = output_errors(task, outs, refs)
                except Exception as e:  # keep going: a failing case is a finding
                    record["error"] = f"{type(e).__name__}: {e}"[:1000]
                records.append(record)
                print(json.dumps(record, allow_nan=False), flush=True)
    out_path = pathlib.Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"task": task["name"], "jax": jax.__version__, "devices": [str(d) for d in jax.devices()],
         "records": records}, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
