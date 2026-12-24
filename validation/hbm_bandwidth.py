"""Measure achievable HBM read bandwidth on one device: the floor for weight-streaming tasks.

Times a jitted reduction over a large bf16 array (reads it once, writes a scalar) and a copy (reads
and writes it). Prints JSON with medians over fresh-input repetitions.

usage: python validation/hbm_bandwidth.py [--gib 2] [--reps 30]
"""
import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp


def median_ms(fn, x, reps):
    jax.block_until_ready(fn(x))  # compile and warm up outside the clock
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(x))
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples), samples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gib", type=float, default=2.0)
    p.add_argument("--reps", type=int, default=30)
    a = p.parse_args()
    n = int(a.gib * 2**30) // 2
    x = jax.random.normal(jax.random.key(0), (n // 4096, 4096), jnp.bfloat16)
    nbytes = x.size * 2
    read_ms, read_s = median_ms(jax.jit(lambda v: jnp.sum(v, dtype=jnp.float32)), x, a.reps)
    copy_ms, copy_s = median_ms(jax.jit(lambda v: v * jnp.bfloat16(2)), x, a.reps)
    print(json.dumps({
        "device": str(jax.devices()[0]), "jax": jax.__version__, "bytes": nbytes,
        "read_ms": read_ms, "read_GBps": nbytes / read_ms / 1e6,
        "copy_ms": copy_ms, "copy_GBps_read_plus_write": 2 * nbytes / copy_ms / 1e6,
        "read_samples_ms": read_s, "copy_samples_ms": copy_s,
    }, indent=1))


if __name__ == "__main__":
    main()
