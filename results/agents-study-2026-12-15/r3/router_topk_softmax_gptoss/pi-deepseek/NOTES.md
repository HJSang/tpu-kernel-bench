# router_topk_softmax_gptoss — approach

**Decode / small token counts (t % 8 == 0, t <= 512):** one fused Pallas TPU kernel, grid=(1,),
one program per call, so the whole call is a single device program:
- one DMA of the contiguous x tile ([t, 2880], the full array), one of w ([2880, 32], full array)
- `jnp.dot` on the MXU with `preferred_element_type=float32`, plus the [32] bias broadcast over
  rows, rounded to bf16 — matches `bf16(x @ w + b)`
- top-4 by 4 rounds of (row max, argmax via `max(where(a == m, 31 - col, -1))`, mask with -inf),
  accumulated into [t, 4] with a slot iota (bf16-exact compare, smallest index wins ties)
- softmax of the four selected logits in f32, stored as bf16; ids stored int32.

**Prefill (8192):** unchanged plain-JAX path (XLA GEMM, `top_k`, softmax) — that workload is
memory bound on the 47 MB activation stream, so I kept the baseline's path rather than risk it.

**Checked:** `scan_solution.py`, `lower_check` (all errors null), CPU harness on 4+ seeds and
interpret mode on 7/8/56/64/128 tokens x 6 seeds: ids bit-exact, weights exact.

**Expected speedups:** decode ~2.5–4x (baseline 4.12 us is several kernels; mine is one ~1–1.5 us
program over 0.55 MB); prefill ~1.0x (identical path).
