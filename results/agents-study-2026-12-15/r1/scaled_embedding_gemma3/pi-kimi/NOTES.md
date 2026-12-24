## Approach

For prefill, a Pallas TPU kernel processes 128 tokens per program. It issues scalar-row asynchronous DMA gathers from the HBM embedding table directly into the output VMEM block, waits for the copies, multiplies by the bf16 scale 73.5 in place, and stores the result. This fuses gather and scaling and avoids a separate gathered HBM intermediate. Padded rows are clamped to row zero and masked by the output block machinery. VMEM use is about 1.4 MiB per output block, below the default limit.

Decode and the small odd-token workload retain the plain JAX baseline, avoiding any regression on the 4.47 µs launch-sensitive decode case.

## Checks

- TPU v7x lowering: all three workloads pass with `error: null`.
- Solution scanner: passes.
- Reduced-vocabulary CPU interpret tests at token counts 7, 64, 128, 129, and 256 match the baseline bit-for-bit, including partial blocks.
- The full harness’s odd-token test could not run here because its four full 2.8 GB input tables exhausted sandbox memory.

## Expected speed

- `gemma3_27b_decode_b64`: parity, since it uses the baseline.
- `gemma3_27b_prefill_8192`: expected roughly 1.5–2x from eliminating intermediate HBM traffic and using full-row asynchronous DMAs; the operation remains memory-bandwidth bound.
