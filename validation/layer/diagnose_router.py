"""Post hoc CPU reference and TPU routing audit for the Qwen3-MoE baseline. No scoring writes."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import FunctionType

sys.dont_write_bytecode = True

import numpy as np

from tkb import harness
from validation.score_parallel import pinned_env

TASK = Path("dataset/problems/L3/qwen3_30b_a3b_layer_decode")
WORKLOAD = "qwen3_30b_a3b_decode_b64_ctx2048"


def with_globals(fn, **overrides):
    return FunctionType(fn.__code__, fn.__globals__ | overrides, fn.__name__, fn.__defaults__, fn.__closure__)


def instrument(base):
    def run(**inputs):
        captured = []

        def experts(f, ids, weights, w_gate_up, w_down):
            captured.append(ids)
            return base.experts(f, ids, weights, w_gate_up, w_down)

        outputs = with_globals(base.run, experts=experts)(**inputs)
        ids, = captured
        return (*outputs, ids)

    return run


def reference(ref, inputs, selected):
    trace = {}

    def observe(f, router, normalize):
        ids, weights, tied = ref.route(f, router, normalize)
        logits = ref.bf16(f @ ref.f64(router))
        top = np.sort(logits, axis=1)[:, -ref.TOP_K - 1:]
        step = ref.tie_gap(top[:, 1]) / ref.TIE_STEPS
        trace.update(ids=ids, tied=tied, gap=(top[:, 1] - top[:, 0]) / step)
        return ids, weights, tied

    original = with_globals(ref.run, route=observe)(**inputs)
    changed = np.any(np.sort(selected, axis=1) != np.sort(trace["ids"], axis=1), axis=1)

    def force(f, router, normalize):
        # Change membership alone. Preserve reference order on rows with the same expert set.
        ids = np.where(changed[:, None], selected, trace["ids"])
        probs = ref.softmax(ref.bf16(f @ ref.f64(router)))
        weights = np.take_along_axis(probs, ids, axis=1)
        weights /= weights.sum(axis=1, keepdims=True)
        return ids, ref.bf16(weights), trace["tied"]

    forced = with_globals(ref.run, route=force)(**inputs)
    return original, forced, changed, trace


def row_errors(out, target, tol):
    error = np.where(np.isnan(target), 0, np.abs(out.astype(np.float64) - target))
    bound = tol["atol"] + tol["rtol"] * np.nan_to_num(np.abs(target))
    return (error > bound).sum(axis=1), (error / bound).max(axis=1)


class CacheMiss(Exception):
    """Stop before the harness could write to the scoring cache."""


def cache_miss(**inputs):
    raise CacheMiss()


def audit_set(task, axes, key, ref, plain, probe):
    import jax.numpy as jnp

    inputs, cached = harness.inputs_and_references(task, axes, key, cache_miss)
    dev = {k: jnp.asarray(v) for k, v in inputs.items()}
    actual = tuple(np.asarray(x) for x in plain(**dev))
    observed = tuple(np.asarray(x) for x in probe(**dev))
    if len(actual) != 3 or len(observed) != 4 or len(cached) != 3:
        raise ValueError("Unexpected output count")
    identical = [x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
                 for x, y in zip(actual, observed[:3])]
    selected = observed[3]
    if selected.shape != (axes["batch"], ref.TOP_K) or selected.dtype.kind not in "iu":
        raise ValueError("Unexpected expert index array")
    if selected.min() < 0 or selected.max() >= axes["experts"] or np.any(np.diff(np.sort(selected, axis=1)) == 0):
        raise ValueError("Invalid expert membership")
    checks = [harness.check([x], [y], task | {"outputs": {name: spec}}) is None
              for x, y, (name, spec) in zip(actual, cached, task["outputs"].items())]
    result = dict(bitwise=identical, baseline_pass=all(checks), output_pass=checks)
    if not all(np.isfinite(x).all() for x in actual):
        return result
    before, bmax = row_errors(actual[0], cached[0], task["tolerance"])
    result.update(compared=int(np.isfinite(cached[0]).sum()), bad_before=int(before.sum()),
                  bad_rows=int((before > 0).sum()), max_multiple=float(bmax.max()),
                  max_abs_error=float(np.nanmax(np.abs(actual[0].astype(np.float64) - cached[0]))))
    if not all(identical):
        return result
    original, forced, changed, trace = reference(ref, inputs, selected)
    result["cache_match"] = all(np.array_equal(x, y, equal_nan=True) for x, y in zip(cached, original))
    if not result["cache_match"]:
        return result
    tied = trace["tied"]
    keep = ~tied
    if not np.array_equal(np.isnan(forced[0]), np.isnan(original[0])):
        raise ValueError("Unexpected change to tie mask")
    after, amax = row_errors(actual[0], forced[0], task["tolerance"])
    result.update(forced_pass=harness.check(actual, forced, task) is None,
                  masked_rows=int(tied.sum()),
                  changed_masked=int((changed & tied).sum()), changed_compared=int((changed & keep).sum()),
                  reordered_only=int((~changed & keep & (selected != trace["ids"]).any(axis=1)).sum()),
                  bad_after=int(after.sum()),
                  errors_on_changed_rows=int(before[changed].sum()),
                  errors_on_unchanged_rows=int(before[~changed].sum()))
    affected = keep & (changed | (before > 0) | (after > 0))
    result["rows"] = [dict(changed=bool(changed[i]), gap_steps=float(trace["gap"][i]),
                           before=int(before[i]), after=int(after[i]),
                           max_multiple_before=float(bmax[i]), max_multiple_after=float(amax[i]))
                      for i in np.flatnonzero(affected)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-file", type=Path, required=True)
    parser.add_argument("--chip", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    env = pinned_env(args.chip)
    os.environ.clear()
    os.environ.update(env)
    import jax

    if jax.default_backend() != "tpu" or len(jax.local_devices()) not in (1, 2):
        raise RuntimeError("Expected one pinned TPU chip")
    seed = int(args.seed_file.read_text())
    task = harness.load_task(TASK)
    (w, axes), = [(i, x["axes"]) for i, x in enumerate(task["workloads"]) if x["id"] == WORKLOAD]
    base = harness.load_impl(TASK / "baseline.py")
    ref = harness.load_impl(TASK / "reference.py")
    plain, probe = jax.jit(base.run), jax.jit(instrument(base))
    sets = [audit_set(task, axes, [seed, w, i], ref, plain, probe) for i in range(harness.INPUT_SETS)]
    print(json.dumps(dict(sets=sets), indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except CacheMiss:
        raise SystemExit("Expected an existing TKB_REF_CACHE for all four inputs") from None
    except Exception as error:
        raise SystemExit(f"Router audit failed ({type(error).__name__})") from None
