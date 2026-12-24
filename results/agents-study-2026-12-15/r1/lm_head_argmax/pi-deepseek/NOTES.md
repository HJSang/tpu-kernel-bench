# lm_head_argmax — fused streaming kernel (Pallas/TPU)

## Approach
`run` picks a path from shapes only:

* **batch == 1** (and vocab < 128): the plain baseline path
  (`jnp.dot(..., float32)` + `argmax` + `max`). At batch 1 the `[1, vocab]`
  logits fit in VMEM, so XLA already streams the weights at peak bandwidth
  (~3.2 TB/s). Nothing to gain, so the baseline program is kept byte-identical:
  guaranteed parity, zero risk.
* **batch > 1**: one Pallas kernel, one program, `pl.loop` over vocab chunks
  (N = 1024 or 768 columns, 3 VMEM buffers, 13–18 MiB). Each step: async HBM→VMEM
  DMA of a `[hidden, N]` bf16 weight block (3-deep prefetch, DMA semaphores),
  MXU `dot` with float32 accumulation, then a running `(max, argmax)` in VMEM:
  `max`, mask non-max columns, `min` index → exact lowest-index tie rule. The
  last chunk starts at `vocab - N` (overlaps its predecessor) so every DMA is
  full size and in bounds; duplicates give identical values/indices, so ties
  stay exact. The `[batch, vocab]` float32 logits never touch HBM — that HBM
  round trip (write + 2 reads, ~117 MB at qwen-b64, ~98 MB at llama-b64) is what
  the baseline pays and the only traffic this kernel removes; weights are read
  exactly once, the floor.

## Checked
CPU interpret mode: all 4 workloads (4 input sets, seeds 0/7/99) pass, plus
crafted exact-tie cases (cross-chunk, overlap, adjacent, all-equal). TPU v7x
lowering: all workloads `null`. `scan_solution.py` clean.

## Expected
qwen3_4b_decode_b64 ≈ 0.236 ms vs 0.271 (‑13%); llama31_8b_decode_b64 ≈ 0.32 ms
vs 0.343 (‑7%); qwen3_4b_decode_b1 exactly the baseline. Wins come from
eliminating logits spill traffic while staying DMA-bound.
