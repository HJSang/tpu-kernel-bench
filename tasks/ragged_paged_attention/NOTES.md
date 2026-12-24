# Upstream evidence

All line numbers refer to the saved upstream files named in the task prompt.

- `kernel.py:73-148`: `ref_ragged_paged_attention` argument order, interleaved `0::2` K and `1::2` V
  layout, page gather and flattening, `repeat` for grouped-query attention, right-aligned causal mask,
  softmax, and concatenated outputs. `reference.py` is a direct float64 translation with optional
  sliding-window, soft-cap, and K/V-scale features disabled. The finite default mask is defined at
  `kernel.py:32` and applied at `kernel.py:142`.
- `kernel.py:152-213`: dynamic validation. Inputs satisfy active sequence count, sufficient pages,
  total query length, and `q_len <= kv_len`. This package additionally fixes all sequences active and
  `cu_q_lens[-1] == q.shape[0]`, so the upstream reference's concatenation has the same shape as the
  kernel's full-`q` output (`kernel.py:895`).
- `kernel.py:216-281`: static shapes and required int32 metadata, even combined-KV-head count, and
  divisibility of Q heads by KV heads.
- `kernel.py:683-728`: head tiling restrictions. The workloads use bfloat16, head dimension 128, and
  `(num_q_heads, num_kv_heads) = (4, 1), (4, 2), or (8, 2)` to satisfy the fully-tiled-head path.
- `kernel.py:732-770` and `kernel.py:777-899`: public call signature, defaults, scalar-prefetch order,
  and invocation. `shipped.py` passes the six array arguments positionally in exactly that order and
  fixes only `sm_scale=head_dim**-0.5`; it leaves optional masks/scales and block sizes at their defaults.
- `tuned_block_sizes.py:1445-1481`: automatic block-size lookup and clamping to `pages_per_seq` and
  `max_num_batched_tokens`. No hand-chosen tuning is hidden in this task.

# Must check on a real TPU / uncertainties

- Nothing has been executed. In particular, verify that the tiny query blocks (2 and 5 tokens),
  16-token pages, and small head counts compile and run on every target TPU generation. The upstream
  validator permits them, but Mosaic layout constraints may be stricter than the Python checks.
- `rtol=atol=0.01` is uncalibrated. Compare shipped and baseline outputs against the float64 reference
  on all four input sets before treating numerical differences as kernel bugs. The reference does not
  model the upstream softmax weights' bfloat16 cast, while baseline and shipped do.
- The baseline gathers the full logical page table and then gathers it again per query token. The
  128-sequence, 2048-position workload can require substantial HBM and compile time; confirm memory
  use and that this remains a useful XLA comparison. Input generation also holds four complete caches.
- Automatic block sizes differ by TPU version. Timed comparisons must record device kind and JAX
  version; do not assume the tuning-table entry used on one generation applies elsewhere.
- The task deliberately avoids inactive sequences and unused query rows because the upstream reference
  returns only active rows while the Pallas call allocates the full query shape. Extending the task to
  those cases requires defining padding semantics rather than guessing them.

# Known-wrong variants that must be rejected

1. **Ignore the page table.** In `reference.py`, replace `indices = page_indices[i]` with
   `indices = np.arange(page_indices.shape[1])`, thereby reading the first physical pages for every
   sequence instead of the randomly permuted pages. Keep every other line unchanged. Both tiny
   workloads should reject this decisively.
2. **Drop the right-aligned causal offset.** Replace
   `q_span = (kv_len - q_len) + np.arange(q_len)[None, :, None]` with
   `q_span = np.arange(q_len)[None, :, None]`. This incorrectly aligns queries with the beginning of the cache instead
   of the final `q_len` positions. It corrupts decode as well as mixed prefill and must fail both tiny
   workloads.
