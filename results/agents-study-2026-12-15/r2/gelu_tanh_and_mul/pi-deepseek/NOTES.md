# gelu_tanh_and_mul — TPU v7x notes

## Approach
`gelu = 0.5x(1+tanh(y))` rewritten as `x·sigmoid(2y)`, with `-log2(e)` folded
into the polynomial constants:

    p = x·(A·x² + B)   A = -2c·0.044715·log2e, B = -2c·log2e
    gelu = bf16(x / (1+exp2(p))),  out = gelu · up

7 vector ops/element (sq, fma, mul, exp2, add, rcp, mul) vs ~12 for the
baseline's f32 tanh chain, no cancellation (|x| large → 0 or x exactly). f32
throughout, one bf16 rounding before the bf16 product, as the reference does.

Paths from static shape only:
* tokens ≤ 512, multiple of 8 (decode 64): Pallas, one program,
  `emit_pipeline` over 8-token slabs, gate/up as two index maps of the same HBM
  ref (no split copy), 4× multi-buffered prefetch, 2 out buffers (~3.4 MiB
  VMEM). Deeper pipeline than XLA's loop, half the math.
* else (prefill 4096, odd 7): plain JAX fusion — same memory pattern as
  baseline, strictly fewer ops.

## Checks
scan OK; harness `--untimed-only` OK; `lower_check` TPU7x clean on all 3
workloads; interpret-mode Pallas numerics exact (0 bad at 8/16/64 tokens);
plain path 0 bad incl. ±1e4, ±88.

## Expected
decode: memory-roof bound, 1.1–1.4× vs 5.334 µs. prefill: memory-bound, op cut
may give 1.0–1.1× vs 0.209 ms.
