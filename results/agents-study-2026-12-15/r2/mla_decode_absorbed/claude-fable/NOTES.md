# mla_decode_absorbed — notes

**Approach.** `q_abs` (with the softmax scale folded in, cast to bf16) and the final `w_uv` projection stay
as XLA einsums. Everything touching the cache is one Pallas kernel, grid `(batch,)`, one request's whole
`c_kv`/`k_pe` block per step (read once; no `[B,128,C]` float32 logits hit
HBM). Inside, 1024-slot sub-chunks run a flash-attention style online softmax (bf16 MXU matmuls, f32
accumulation, bf16 probabilities); sub-chunks past `seq_lens[b]` are skipped with `pl.when`, and only the
sub-chunk containing the sequence end pays for the poison mask. Shapes outside the kernel's assumptions
(the capacity-64 workload) take the baseline path unchanged.

**Checked (CPU only, no TPU here).** `scan_solution` clean; `lower_check` null on all three workloads;
harness correctness on the untimed workload and, in interpret mode, on both full-size timed workloads
(all `"error": null`, four input sets each); edge lengths 1/1024/1025/2047/4095/4096 match the reference with the
same error profile as the baseline.

**Expected (not measured).** Baseline looks HBM-traffic bound (~0.4 GB / ~1.5 GB moved). The kernel moves
~75 MB / ~300 MB and does ~60% of the matmul/exp work. Guess: b8_c8192 ~0.05–0.08 ms (2–3x),
b64_c4096 ~0.15–0.25 ms (2–3.5x). Risk: Mosaic VMEM/codegen behaviour could not be tested.
