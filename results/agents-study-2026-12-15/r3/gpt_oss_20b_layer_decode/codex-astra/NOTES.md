# GPT-OSS decode

The JAX implementation computes attention over the aligned cache and handles the current token separately. Both paths share a bf16 maximum subtraction and a float32 denominator that includes the sink. The current value joins the float32 accumulator before rounding. The expert loop retains ascending expert order and bf16 rounding.

## Expected speedups

- **decode_b8_ctx8192 — about 1.3×.** With roughly independent top-four routes, about 21 of 32 experts are active. Branches skip both matrix reads for each unused expert, saving roughly 550 MB before accounting for branch overhead.
- **decode_b64_ctx4096 — about 1.05×.** Almost all experts should be active, so the loop stays dense. Splitting out the current token and eliminating the second maximum reduction reduced compiled temporary storage from 106 MB to 36 MB.

Both estimates are unmeasured. No TPU was available.

## Checks

The scanner passed. All four odd_batch_cache input sets passed the CPU harness. All shapes passed lower_check and offline TPU7x compilation with libtpu 0.0.53.1. I inspected the compiled batch-8 program to confirm that expert weight reads stay inside the conditional branches.
