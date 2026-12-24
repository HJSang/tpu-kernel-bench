"""Measure SparseMLA output errors without changing tolerances or timing kernels."""

import argparse
import json
import pathlib

import jax
import jax.numpy as jnp
import ml_dtypes  # noqa: F401  registers bfloat16 with NumPy
import numpy as np

from tkb import harness


def error_metrics(output, reference, tolerance):
    output = np.asarray(output, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    error = np.abs(output - reference)
    limit = tolerance["atol"] + tolerance["rtol"] * np.abs(reference)
    return {
        "max_abs": float(error.max()),
        "p99_abs": float(np.percentile(error, 99)),
        "p999_abs": float(np.percentile(error, 99.9)),
        "mean_abs": float(error.mean()),
        "reference_abs_max": float(np.abs(reference).max()),
        "outside_fraction": float((error > limit).mean()),
        "max_error_in_tolerance_units": float((error / limit).max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="tasks/sparse_mla_fwd")
    parser.add_argument("--input-sets", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    task = harness.load_task(args.task)
    reference = harness.load_impl(task["dir"] / "reference.py").run
    records = []
    for implementation in ("baseline", "shipped"):
        fn = jax.jit(harness.load_impl(task["dir"] / f"{implementation}.py").run)
        for workload_index, workload in enumerate(task["workloads"]):
            for input_set in range(args.input_sets):
                host = harness.make_inputs(
                    task, workload["axes"], np.random.default_rng([0, workload_index, input_set])
                )
                expected = harness.as_tuple(reference(**host))
                device = {name: jnp.asarray(value) for name, value in host.items()}
                record = {
                    "implementation": implementation,
                    "workload": workload["id"],
                    "input_set": input_set,
                }
                try:
                    actual = harness.as_tuple(jax.block_until_ready(fn(**device)))
                    record["outputs"] = {}
                    for (name, spec), output, ref in zip(task["outputs"].items(), actual, expected):
                        tolerance = task["tolerance"] | spec.get("tolerance", {})
                        record["outputs"][name] = error_metrics(output, ref, tolerance)
                except Exception as error:
                    record["error"] = f"{type(error).__name__}: {error}"
                records.append(record)
                print(json.dumps(record), flush=True)

    result = {
        "jax": jax.__version__,
        "devices": [str(device) for device in jax.devices()],
        "records": records,
    }
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
