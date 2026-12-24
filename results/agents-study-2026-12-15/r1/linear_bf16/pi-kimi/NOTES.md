## Approach

The three large prefill GEMMs retain the baseline XLA `jnp.dot` path, as does the irregular correctness workload. The two batch-64, weight-streaming workloads use a nested Pallas TPU pipeline. It loads 512-deep reduction slabs with double buffering, accumulates in float32 VMEM, and converts/stores each output tile only once. o_proj uses one 4096-column tile; the LM head uses 8192-column tiles to reduce activation reloads and program overhead. Masked final tiles handle the LM head's tail.

## Checks

- `scan_solution.py`: passed.
- CPU harness, untimed correctness workload: passed.
- TPU7x lowering: all six workloads returned `null` errors.
- TPU interpret tests covered exact and partial output tiles, multiple reduction steps, the 8192-column configuration, and the full 64x4096x4096 o_proj shape; all were within tolerance.
- Estimated scoped VMEM is about 10 MiB (o_proj) and 19 MiB (LM head), including pipeline buffers.

## Expected timed speedups

- llama31_8b_fused_qkv_prefill_8192: **1.00x** (baseline path).
- llama31_8b_o_proj_decode_b64: **1.15–1.35x**, from continuous weight streaming and avoiding intermediate output stores.
- gemma3_27b_down_prefill_2048: **1.00x** (baseline path).
- deepseek_v3_q_b_proj_prefill_2048: **1.00x** (baseline path).
- qwen3_4b_lm_head_decode_b64: **1.00–1.08x**, from fewer tile launches and little traffic beyond the weights; this workload remains bandwidth-bound.
