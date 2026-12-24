## Approach

The three prefill workloads use the baseline XLA `jnp.dot` path: their measured 897–912 TFLOP/s leave little headroom over the MXU roofline. Qwen LM-head decode also stays on XLA because its 0.2411 ms time already corresponds to about 3.2 TB/s of weight traffic.

Llama o-proj decode uses a Pallas TPU kernel with float32 accumulation and bf16 output. It streams 512x4096 weight panels, keeps a 64x4096 float32 accumulator in VMEM, converts only after the final K panel, and uses parallel N / sequential K grid semantics. Input and accumulator storage is roughly 10 MiB including double buffering, below the 32 MiB limit.

## Checks

- Static solution scan: passed.
- CPU untimed harness (`odd_projection`): passed.
- TPU v7x lowering: all six workloads returned `null` errors.
- Full Llama decode shape exercised in Pallas CPU interpret mode; output shape/dtype correct, with only reduction-order rounding versus XLA (maximum bf16 delta 0.0078125).

## Expected speed

No TPU is available here, so these are roofline estimates rather than measurements: Llama fused-QKV prefill 1.0x, Gemma down prefill 1.0x, DeepSeek q_b prefill 1.0x, Qwen LM-head decode 1.0x. Llama o-proj decode should gain roughly 1.10–1.25x: wide panels reduce repeated activation traffic and tile overhead, while its 32 MiB weight stream has a roughly 12 us HBM floor versus the 15.41 us baseline.
