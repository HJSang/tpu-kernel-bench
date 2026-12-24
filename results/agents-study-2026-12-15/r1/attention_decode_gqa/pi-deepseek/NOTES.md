# attention_decode_gqa — approach and expected speedup

**Approach.** One fully vectorised grouped-query decode: the batch and all query
heads are handled together, so the baseline's `jax.lax.map` over requests and
heads (256 sequential tiny dots) disappears.

* `q` is viewed as `[b, kvh, G, 128]` so the group structure needs no gather.
* scores = one batched bf16 matmul `einsum('bgid,btgd->bgit')` with float32
  accumulation, read straight off the untouched `[b, cap, kvh, 128]` cache
  layout (contraction on the contiguous 128 axis), then bf16-rounded and scaled
  exactly like the reference.
* one `where` on `arange(cap) < seq_lens` discards every poisoned slot (-1e30),
  float32 softmax, bf16 probabilities, and a second batched bf16 matmul against
  `v_cache` with float32 accumulation.

Only two dots and two cache reads (each element read once, 2·B·cap·kvh·128·2
bytes), no transposed copy of the caches, no per-request loop. Both dots lower
with the contraction on the natural axis (verified in the StableHLO for TPU7x),
so the cost is HBM bound.

**Checked.** `/work/solution.py` passes the CPU correctness check on all three
workloads (4 input sets each, poison included), `lower_check` lowers with no
error at every workload's shapes, and `scan_solution.py` reports nothing.

**Expected speedup (device time).** Traffic ≈ 0.27 GB (b8/cap8192) and 1.07 GB
(b64/cap4096) versus 2.86 ms / 17.9 ms for the baseline, whose `lax.map` costs
256 serialised head-steps; at ~2.8 TB/s that is ≈0.10–0.15 ms and ≈0.4–0.5 ms,
i.e. roughly 20x and 35x. The remaining upside (skipping invalid blocks on the
device) needs in-kernel dynamic trip counts, whose TPU compile/perf risk I could
not measure here, so I kept the safe path.
