# Zero-centered RMSNorm (Qwen3.5), W=5120, bf16

## Approach
Two paths, chosen from the static shapes in `run`:

* **rows = 64 (decode, timed).** One fused Pallas program (`grid=()`, block = the
  whole tile): load x into VMEM once, `sum(x*x, -1)`, `rsqrt(mean+eps)`, multiply
  by `1+w` in float32, one bf16 cast, store. The plain-JAX form compiles to two
  TPU programs (row reduce, then normalize) and reads x twice; at 3.4 us that
  workload is launch-latency bound, so one launch and one HBM read should win.
* **rows = 8192 (prefill, timed).** Plain-JAX path, kept byte-identical to the
  baseline: I diffed the exported TPU StableHLO, its program is structurally
  identical to the baseline's, so it cannot regress there (no TPU here to tune a
  streaming kernel safely).
* **rows = 37 (correctness only).** Plain JAX; 37 is not a legal Pallas block
  multiple, so the risky path is not taken.

## Checked
`scan_solution.py` clean; `tkb.lower_check` lowers all three workloads for TPU7x
(no errors); official harness `--no-time` passes all three workloads, all 4 input
sets, seeds 0/1234/999. Worst error 0.17x of the tolerance limit (Pallas),
0.26x (plain path).

## Expected speed
64 rows: ~1.3-1.5x (one program, one read of x, instead of two programs).
8192 rows: 1.0x by construction.
