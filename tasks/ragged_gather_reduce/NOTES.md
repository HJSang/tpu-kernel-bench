# Ragged gather-reduce implementation notes

All source references use Tokamax commit
`9f1e8fb69d5d59a2235e7c80e01e1db34cb26928`.

## Upstream evidence used

- `tokamax/_src/ops/ragged_gather_reduce/api.py:46-98`: public arguments,
  flattened route layout, output shape, FP32 accumulation, and implementation
  selection. Passing only `implementation="mosaic_tpu"` selects the Pallas
  wrapper but does not bypass that wrapper's small-input XLA path.
- `base.py:35-57`: positive `reduce_group_size`, divisibility of the flat
  route count, and shared argument binding.
- `reference.py:18-57`: invalid routes contribute nothing, all-invalid tokens
  produce zeros, gather precedes masking, and the result is cast to `x.dtype`.
  Consequently masked routes still use in-bound indices in this task.
- `pallas_mosaic_tpu.py:39,56-60,108-112`: the exact small-input condition,
  `x.size * x.dtype.itemsize * 2 < 0.6 * vmem_capacity_bytes`, and fallback to
  the pure-JAX reference. Lines 158-165 require a TPU SparseCore with 16
  lanes.
- `pallas_mosaic_tpu_kernel.py:41-47,196-227`: 64-token destination blocks,
  20-bit source indices, BF16-only support, hidden-width constraints, and the
  source-row limit. Lines 494-585 implement stable valid-route compaction and
  guard the fixed-two-route fast path with an adjacency check. Lines 588-708
  are the directly invoked kernel entry point, including odd source-row and
  destination-token padding.
- `test_base.py:28,110-131`: upstream BF16 tolerance band, the statement that
  its at-least-64-MiB source tensors avoid the small-input fallback, the
  8192-token two-route shape, uneven-pair generic-path pattern, partial token
  blocks, and odd source-row coverage.
- `arg_specs.py:56,73-113`: default `num_rows=input_size`; Qwen3.5-397B TP8
  top-k 10, hidden 4096, and prefill-8192 shape. Lines 133-140 define the
  public 16384-route, hidden-7168, group-8 shape.

The task uses two-dimensional route arrays so `routes_per_token` is a static
shape available inside the harness-jitted function. Only `shipped.py`
flattens them for upstream. The reference's 32-token loop is solely a float64
memory bound; it preserves route order and duplicates.

## Must be checked on TPU v7

1. No code has been executed. Compile and run the direct low-level kernel on
   both tiny controls, especially 65 tokens and 271 source rows. Inspect the
   compiled executable or a kernel trace to prove that **every** workload uses
   SparseCore; do not accept a high-level API call as proof.
2. Query `pltpu.get_tpu_info().vmem_capacity_bytes` and record the numerical
   fallback threshold. The 64-MiB timed source follows upstream's test claim,
   but this remains a device-specific validation item. The direct entry point
   should bypass the fallback regardless of size.
3. Calibrate `atol=rtol=0.02` over all four harness input sets for baseline and
   shipped. Upstream uses 0.01/0.01 on its distributions, but this task's
   positive random weights and synthetic masks are not calibrated. Add
   cancellation-heavy controls before tightening or claiming broad coverage.
4. The Qwen shape is upstream's serving argument specification, but random
   activations, uniform positive weights, random indices, and 70%-valid routes
   are synthetic. It is not a production profile. Check host/device memory and
   compilation time for its 640-MiB BF16 source and the materialized baseline.

## Known-wrong variants a checker must reject

- Ignoring `valid_rows_mask`, including masked routes, or giving an all-invalid
  token anything other than zero.
- Deduplicating source indices or otherwise counting a repeated index only
  once; dropping route 1 in the first control removes a required second copy.
- Gathering from `indices + 1`, flattening token/route dimensions in the wrong
  order, or reading the unreferenced padding rows as addressed routes.
- Dividing by `routes_per_token`, valid-route count, or weight sum instead of
  returning the weighted sum.
- Omitting or replacing `topk_weights` with ones.
- Returning FP32 rather than BF16, dropping a partial destination block, or
  exposing destination/source padding in the output.
