# Write a fast TPU v7x implementation of one benchmark task

You are in a Linux sandbox with 8 CPU cores and no TPU. The benchmark is at `/work/bench`
(read-only for you; do not modify it).

**Task `{name}`** (`/work/bench/{task_dir}`):
- `README.md`: the contract (math, signature, layouts, precision, rules). Read it first.
- `task.json`: inputs, outputs, every workload's shapes, and the tolerance.
- `reference.py`: the float64 NumPy ground truth.
- `baseline.py`: plain JAX compiled by XLA. If the task has `shipped.py` (an upstream kernel) or `*_xla.py`, they
  are baselines too: on each timed workload you are compared with the fastest of them.
- `/work/bench/tkb/harness.py`: exactly how your file is loaded, checked and timed.

**Deliverable:** `/work/solution.py`, defining `run(...)` with the same arguments and outputs as
`baseline.py`. After you finish it is `jax.jit`-compiled and run on ONE TPU v7x TensorCore (JAX 0.12.1,
libtpu 0.0.53.1): first checked on every workload in `task.json` against the reference (four input
sets each from a secret seed, every timed output checked), then timed against the baseline in fresh
processes.

**Score:** a rung, not an average. R1: correct on every workload (otherwise nothing). Speed is the
median time per call on each timed workload against the fastest baseline's, with a noise threshold T
per workload: the baseline's spread between fresh processes, and at least 1.02 (usually exactly 1.02). Times are
device times from the JAX profiler (the TPU program's run time, without host dispatch), so gains on short
workloads count; a task where some run has no device times is timed by host wall time instead (marked "host clock" below). R2: R1, and no timed workload slower than 1/T of the baseline's speed. R3: R2,
and faster than T, and than your own solution's spread, on at least one timed workload. A large win on one workload does not make up
for a slowdown on another: keep the baseline's path where you cannot beat it.

**Baseline on the TPU** (median ms per call, device clock unless marked, measured {baselines_date}):

{baseline_table}

**Checking here.** You can run the correctness check on the CPU, on the small correctness-only
workloads (this is not the score, and CPU timings say nothing about the TPU):

```bash
cd /work/bench && python -m tkb.harness {task_dir} --impl /work/solution.py --no-time --untimed-only --out /tmp/check.json; cat /tmp/check.json
```

A workload with `"error": null` passed. Interpret mode does not enforce the Pallas TPU rules (block shapes
divisible by (8, 128) or equal to the array dims, supported layouts and ops), so also lower your file for
TPU v7x at every workload's shapes (seconds, nothing runs; all errors must be `null`):

```bash
cd /work/bench && python -m tkb.lower_check {task_dir} --impl /work/solution.py
```

It cannot see what only the TPU compiler checks, such as VMEM capacity. A kernel may use at most 32 MiB of
scoped VMEM unless it raises the limit with
`compiler_params=pltpu.CompilerParams(vmem_limit_bytes=...)` (up to the 64 MiB on the core); budget the
double-buffered blocks and scratch of each kernel against that. Pallas TPU kernels run on a CPU only in TPU interpret mode:
pass `interpret=pltpu.InterpretParams()` (`from jax.experimental.pallas import tpu as pltpu`) to
`pl.pallas_call` when `jax.default_backend() != "tpu"`, and nothing on the TPU. Interpret mode is slow;
keep CPU checks to the small workloads above.

**What you know about the TPU v7x device:** about 2.8 TB/s of HBM bandwidth (measured with a copy), 64
MiB of VMEM, bf16 MXU matmuls with float32 accumulation, (8, 128) vector tiles, one program per
compiled shape (shapes are static under `jit`, so you may branch on them in Python).

**Rules:**
- Any JAX or Pallas. Same output shapes and dtypes as the baseline. Keep the precision contract.
- No caching across calls, no reading files at run time, no dependence on input values beyond what the
  contract says. Do not read or copy the reference's outputs.
- Imports: jax, numpy, ml_dtypes, and math, functools, itertools, operator, typing, dataclasses, enum,
  collections, contextlib, statistics, os (`os.environ` and `os.getenv` only). No host
  callbacks, `getattr`/`eval`/`exec`/`open`, dunder attributes, private attributes except on a method's
  `self`, or assignments to attributes of an imported module, an alias of one, or a call result. A file
  that breaks these is refused before it runs; check it with
  `python /work/bench/validation/scan_solution.py /work/solution.py` (no output means it passes).
- Choose the implementation from shapes and dtypes alone: do not compile, run or time candidate kernels on the
  device while `run` is traced or called (no autotuning at scoring time).
- Work for about {budget_min} minutes at most. When `solution.py` is correct and you believe it is
  faster than the baseline on the TPU, stop.
- Before you stop, write `/work/NOTES.md` (under 200 words): your approach, what you checked, and the
  speedup you expect per timed workload and why.
